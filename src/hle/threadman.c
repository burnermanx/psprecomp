/* psprecomp — ThreadManForUser.
 *
 * Threads, semaphores, event flags and callbacks. This is the largest single
 * dependency any PSP game has: `module_start` typically does nothing but
 * create a thread, start it, and return.
 *
 * ## The execution model
 *
 * Default: StartThread runs inline, and unsatisfied waits return a timeout.
 * PSPRECOMP_REAL_THREADS opts into the experimental model described below.
 *
 * Recompiled functions are ordinary C functions over one register file
 * (`psp_cpu`), so the PSP thread model has to be built out of host threads.
 * What this implements, and why it looks the way it does:
 *
 *   - **One host thread per guest thread.** Each `sceKernelStartThread`
 *     creates a host thread and *returns*, which is the point: a game that
 *     starts a worker and then posts work to it never gets past its
 *     `StartThread` call under the old run-to-completion model, because the
 *     worker's body ran inline and never came back. Measured on LocoRoco: the
 *     worker sat in `while (!flag) sleep();` forever, waiting for the work the
 *     still-unreturned caller was going to post.
 *   - **One CPU at a time, handed over explicitly** (the baton below). The PSP
 *     has a single core and never runs two threads at once, so this is both
 *     faithful and the thing that keeps the shared register file coherent:
 *     whoever holds the baton owns `psp_cpu`, and a thread that gives up the
 *     CPU first saves its registers into its own record and reloads them when
 *     it gets the CPU back. A per-thread `HOST_TLS psp_cpu` would be the
 *     other way to do it, and would put a TLS lookup on every register access
 *     in millions of lines of generated code.
 *   - **Waits hand off the CPU.** `SleepThread` parks for one tick (or a
 *     wakeup), `WaitSema`/`WaitEventFlag` retry until signalled or timed out,
 *     `WaitThreadEnd` parks until the target exits, `DelayThread` parks for its
 *     duration (in virtual time -- see the clock below).
 *   - **A wait is also where time passes**, so it is where an interrupt is
 *     delivered (src/hle/intrman.c) and where other threads get the CPU. An
 *     unbounded wait is retried for at most WAIT_TICKS_MAX ticks: a thread
 *     parked on a flag
 *     that nothing will ever set re-checks it every tick instead of deadlocking
 *     the whole run. That is a deliberate approximation -- the faithful
 *     alternative is a run that stops with no evidence in it.
 *
 * ## The clock
 *
 * Time is virtual: `park_us()` advances it by the amount the guest asked for,
 * and a park of an unbounded duration advances it a tick at a time. Real time
 * is capped (`REAL_TICK_US`) so that a game asking for a 100 ms delay does not
 * make a 30 s bring-up run take minutes. 1 ms of guest time therefore costs at
 * most 400 us per host condition wait on POSIX (rounded up to milliseconds
 * on Windows), excluding CPU handover and host scheduling latency. This is a
 * choice about which resource is scarce during bring-up.
 *
 * ## Host stacks
 *
 * Each guest thread gets a host stack of HOST_STACK_BYTES, not the guest stack
 * size: a recompiled call is a C call, so guest call depth is *host* stack
 * depth, and a MIPS frame of 32 bytes becomes a host frame of a few hundred.
 * The guest stack allocation stays exactly what the firmware would have handed
 * the thread, reachable through $sp, so a guest stack overflow still lands
 * where the guest put it.
 */

#include "psprecomp/hle.h"
#include "psprecomp/log.h"
#include "psprecomp/dispatch.h"
#include "psprecomp/perf.h"

#include <errno.h>
#include <stdlib.h>
#if PSPRECOMP_REAL_THREADS
#include "host_thread.h"
#else
#define HOST_TLS
#endif
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define MAX_THREADS 128
#define MAX_SEMAS   128
#define MAX_FLAGS   128
#define MAX_CBS     64
#define UID_BASE    0x00040000u

/* Virtual microseconds in one scheduler tick, and the most real time a park
 * will ever spend (see the clock note above). */
#define TICK_US      1000ull
#define REAL_TICK_US 400ull
#define FRAME_US     16667ull      /* 59.94 Hz, the vblank a frame wait means */

#define HOST_STACK_BYTES (16u * 1024u * 1024u)

enum { TH_DORMANT = 0, TH_READY, TH_RUNNING, TH_SUSPENDED };

/* What a parked thread is waiting for. A wake is targeted: signalling a
 * semaphore should not wake a thread waiting on a thread to exit. */
enum { W_NONE = 0, W_SLEEP, W_DELAY, W_SEMA, W_FLAG, W_THREAD_END, W_VPL };

static const char *wait_name(int w) {
    switch (w) {
    case W_SLEEP:      return "sleep";
    case W_DELAY:      return "delay";
    case W_SEMA:       return "sema";
    case W_FLAG:       return "event flag";
    case W_THREAD_END: return "thread end";
    case W_VPL:        return "vpl";
    default:           return "-";
    }
}

typedef struct {
    uint32_t uid;
    char     name[32];
    uint32_t entry;
    uint32_t priority;
    uint32_t stack_size;
    uint32_t stack_base;   /* low address of the allocation */
    uint32_t attr;
    uint32_t arglen;       /* sceKernelStartThread arguments, held for the host */
    uint32_t argp;
    uint32_t gp;           /* the creator's $gp, which the thread starts with */
    int      state;
    uint32_t exit_status;
    int      used;

    /* Started, spawned, and has never had the CPU. A park hands the CPU over to
     * it rather than racing the host's scheduler for it -- see the handover in
     * park_us(). Cleared by the thread itself on its first acquisition, so it
     * cannot outlive the thing it describes. */
    int      cpu_pending;

    /* Where this thread's registers live while it does not hold the CPU. */
    psp_cpu_state ctx;

#if PSPRECOMP_REAL_THREADS
    host_thread host;        /* the host thread carrying it, once started */
    int       host_live;

    /* Parked state. `wlock` guards the two fields below; a waker takes it for
     * as long as it takes to set `woken`, so a wakeup cannot land between a
     * thread deciding to park and actually parking. */
    host_mutex wlock;
    host_cond  wcv;
    int             wlock_ready;
    int             woken;        /* consumed by the park */
    int             host_joinable;
#endif
    int             wants_cpu;    /* sitting in baton_wait_free_locked (g_baton_m guards it) */
    int             waiting;      /* 1 while parked */
    int             wait_kind;

    uint64_t wakeups;             /* sceKernelWakeupThread, not yet consumed */
    uint64_t parks;
    uint32_t last_wait_kind;

    int terminated;               /* sceKernelTerminateThread asked for it */
    int delete_after;             /* sceKernelExitDeleteThread: free on the way out */
    int exited;
    int end_waiters;               /* pins a record while WaitThreadEnd parks */
    struct end_ctx *end_waits;     /* nested waits, unwound with the guest */

    jmp_buf  unwind;       /* where sceKernelExitThread returns to */
    int      unwind_set;
} psp_thread;

struct end_ctx { psp_thread *t; struct end_ctx *prev; };

typedef struct {
    uint32_t uid;
    char     name[32];
    int32_t  count;
    int32_t  max_count;
    int      used;
} psp_sema;

typedef struct {
    uint32_t uid;
    char     name[32];
    uint32_t pattern;
    int      used;
} psp_evflag;

typedef struct {
    uint32_t uid;
    char     name[32];
    uint32_t func;
    uint32_t arg;          /* what CreateCallback was given: the callback's first argument */
    /* A callback belongs to the thread that created it, and runs on that thread
     * -- which is why the owner is part of the object rather than a detail of
     * delivery: a notify from anywhere else leaves it pending until its own
     * thread reaches a check point. `0` is the boot thread. */
    uint32_t owner;
    uint32_t notify_arg;   /* the argument of the last notification */
    int      notify_count; /* notifications not yet delivered */
    int32_t  delivery_status;  /* what the callback returned, as sceKernelReferCallbackStatus reports */
    int      used;
} psp_callback;

/* Variable-size pools (see the VPL section below). Their blocks are user-memory
 * blocks tagged with the pool (psp_sysmem_alloc_for), because FreeVpl has to give
 * the right one back and ReferVplStatus has to report a free size that is true. */
#define MAX_VPLS       64

typedef struct {
    uint32_t uid;
    char     name[32];
    uint32_t attr;
    uint32_t pool_size;
    uint32_t free_size;
    int      used;
} psp_vpl;


static psp_thread   g_thread[MAX_THREADS];
static psp_sema     g_sema[MAX_SEMAS];
static psp_evflag   g_flag[MAX_FLAGS];
static psp_callback g_cb[MAX_CBS];
static uint64_t     g_cb_deliveries;        /* callbacks that actually ran */
static uint64_t     g_cb_unresolved;        /* notifications dropped: not a recompiled function */
static uint64_t     g_cb_unresolved_logged;
static uint64_t     g_cb_deliver_deferred;  /* passes that hit the per-tick ceiling */
static int          g_cb_delivering;        /* re-entrance guard, see deliver_callbacks */
static psp_vpl       g_vpl[MAX_VPLS];
static uint32_t     g_next_uid;
static psp_thread  *g_current;      /* whose registers are in psp_cpu, or NULL */
/* The host thread's own record. It has to be separate from g_current: the
 * thread that is ending clears g_current, and the next thread to run is then
 * left with no idea which record is its own -- which silently turns every park
 * into a no-op instead of a block. Measured, on the second guest thread. */
static HOST_TLS psp_thread *g_tls_me;

/* ---- the baton ------------------------------------------------------------
 *
 * The right to execute recompiled code. `g_baton_owned` is who has it; a
 * thread that blocks gives it away and takes it back when it is woken, which
 * is what makes `psp_cpu` coherent without a copy on every register access.
 *
 * The boot thread (whoever calls psp_threadman_reset, normally the host's
 * main) owns it from the start: it is running the module entry before any
 * guest thread exists.
 */
#if PSPRECOMP_REAL_THREADS
static host_mutex g_baton_m  = HOST_MUTEX_INIT;
/* How the baton wakes sleepers. The default is the original behaviour: one
 * condition, every event a broadcast -- except that a broadcast nobody is
 * asleep for is not made (it was a no-op, and a system call). That is the only
 * change to the default, and it cannot change who runs.
 *
 * EMOTIONALSENSE_BATON=targeted is the experiment the round-38 hypothesis
 * asked for: two conditions, g_baton_cv for threads that want to RUN (one is
 * woken, the baton can go to only one of them: no thundering herd) and g_ho_cv
 * for parkers letting someone else go first (handover_wait_locked), who care
 * only that "nobody wants the CPU" became true. It is NOT the default: it
 * removed no handover (the baton is not contended: baton_wake/s is ~0 on a PC)
 * and it changed which thread gets the CPU next, which the virtual-clock speed
 * check noticed (the host's life hold ran 1.3 times per vblank instead of 2:
 * the song ended in a game over). See docs/technical.md. */
static host_cond  g_baton_cv = HOST_COND_INIT;
static host_cond  g_ho_cv    = HOST_COND_INIT;
static int             g_acq_sleepers, g_ho_sleepers;
static int             g_baton_targeted;
static int             g_baton_owned;

/* Host threads sitting in baton_acquire, i.e. wanting the CPU right now. A
 * parker reads it to decide whether it may take the CPU back (see the handover
 * below); a thread that is waiting there has nowhere else to be, so it takes
 * the baton as soon as it is free -- the wait cannot be a deadlock. */
static int             g_baton_waiters;
static uint64_t        g_baton_takes;      /* every acquisition, by anyone */
#endif
static uint64_t        g_handovers;        /* parks that handed the CPU over */
static uint64_t        g_handovers_expired;

/* Per host thread, so a nested park (an interrupt handler that waits) restores
 * its outer nesting on the way back. */
static HOST_TLS int g_tls_depth;
static HOST_TLS int g_tls_intr_depth;
static uint64_t g_created, g_started;

static uint64_t g_switches;         /* baton handovers */
static uint64_t g_parks;
static uint64_t g_wait_gaveup;      /* unbounded waits that ran out of ticks */
static uint64_t g_vtime_us;         /* see the clock note above */

static int      g_fps_limit = 0;    /* 0 = native 59.94 Hz */
static int      g_fps_init = 0;
/* Frame period as a fraction (num/den us), so the native 59.94 Hz timeline is
 * exact: vblank n is at t0 + n * 1001000/60 us, with no accumulated error. */
static uint64_t g_frame_num = 1001000ull, g_frame_den = 60;
static uint64_t g_frame_t0_us = 0;
static uint64_t g_frame_index = 0;

/* Guest-visible clock. Real time since boot, except in deterministic mode
 * (EMOTIONALSENSE_CLOCK=virtual), where it is one frame period per frame so
 * --frames runs are reproducible and fast. */
static int      g_clock_virtual = 0;
static uint64_t g_boot_mono_us = 0;

void psp_threadman_set_fps_limit(int fps) {
    g_fps_init = 1;
    g_fps_limit = fps;
    if (fps <= 0) {
        g_frame_num = 0; /* uncap */
    } else {
        g_frame_num = 1000000ull;
        g_frame_den = (uint64_t)fps;
    }
}

int psp_threadman_get_fps_limit(void) {
    return g_fps_limit;
}

static void frame_pacing_init_if_needed(void) {
    if (g_fps_init) return;
    g_fps_init = 1;
    const char *uncap = getenv("EMOTIONALSENSE_UNCAP");
    if (uncap && (uncap[0] == '1' || uncap[0] == 'y' || uncap[0] == 'Y')) {
        g_fps_limit = 0;
        g_frame_num = 0;
        return;
    }
    const char *env_fps = getenv("EMOTIONALSENSE_FPS");
    if (env_fps && *env_fps) {
        int v = atoi(env_fps);
        if (v > 0) {
            g_fps_limit = v;
            g_frame_num = 1000000ull;
            g_frame_den = (uint64_t)v;
            return;
        } else if (v == 0) {
            g_fps_limit = 0;
            g_frame_num = 0;
            return;
        }
    }
    /* Native: the game's own 59.94 Hz. */
    g_fps_limit = 0;
    g_frame_num = 1001000ull;
    g_frame_den = 60;
}

/* Monotonic microseconds, for pacing. host_deadline_us is already monotonic
 * (QPC on Windows, CLOCK_MONOTONIC on POSIX). */
static uint64_t mono_us(void) {
#if PSPRECOMP_REAL_THREADS
    return host_deadline_us();
#else
    return (uint64_t)time(NULL) * 1000000ull;
#endif
}

/* Host monotonic microseconds, for traces that compare host and guest time. */
uint64_t psp_host_mono_us(void) { return mono_us(); }

/* The clock the guest reads: uptime in microseconds. g_vtime_us stays internal
 * scheduler accounting and is no longer visible to the game. */
uint64_t psp_clock_us(void) {
    /* Virtual mode has to advance on every wait, not only on frame waits: the
     * video player blocks on its vblank event flag before it ever reaches
     * sceDisplayWaitVblankStart, so a clock tied to the frame counter would
     * never move and the vblank interrupt would never be delivered. */
    if (g_clock_virtual) return g_vtime_us;
    return mono_us() - g_boot_mono_us;
}

/* The real vblank timeline, independent of whether the guest asked to wait:
 * the video player's interrupt handler has to fire even while the main thread
 * is blocked on something else. */
uint64_t psp_vblank_index(void) {
    if (g_clock_virtual) return g_vtime_us / 16683ull;
    if (!g_frame_num || !g_frame_t0_us) return g_frame_index;
    return (mono_us() - g_frame_t0_us) * g_frame_den / g_frame_num;
}

/* The handovers, one line each, on request: PSPRECOMP_TRACE_SCHED=1. Bounded,
 * and the bound announces itself -- a trace that goes quiet has to be
 * distinguishable from one that was silenced. */
#define SCHED_TRACE_MAX 2000
static int g_trace_sched;
#if PSPRECOMP_REAL_THREADS
static int g_trace_init;
static uint64_t g_trace_n;
#endif
#define TRACE_SCHED(...) do { \
    if (!g_trace_init) { g_trace_init = 1; const char *v_ = getenv("PSPRECOMP_TRACE_SCHED"); g_trace_sched = v_ && v_[0] == '1'; } \
    if (g_trace_sched && g_trace_n < SCHED_TRACE_MAX) { \
        g_trace_n++; \
        psp_log("[sched %llu] ", (unsigned long long)g_trace_n); \
        psp_log(__VA_ARGS__); \
        if (g_trace_n == SCHED_TRACE_MAX) \
            psp_log("[sched] %d lines is the limit; the rest is counted, not printed\n", SCHED_TRACE_MAX); \
    } \
} while (0)

#if !PSPRECOMP_REAL_THREADS
volatile int psp_preempt_req;
#endif
#if PSPRECOMP_REAL_THREADS
/* ---- preemption at loop back-edges (round 38h) -----------------------------
 *
 * The PSP's kernel is preemptive by priority: a sound thread that becomes ready
 * interrupts a lower-priority thread that is busy loading, and the music goes on.
 * Here the baton changes hands only inside firmware calls, so a guest thread that
 * computes for 150 ms (the loading of a song) keeps the sound threads waiting
 * for 150 ms and the audio ring (70 ms) runs dry. The generated code marks every
 * loop back-edge with PSP_LOOP, which reads `psp_preempt_req`; when it is set it
 * calls psp_preempt_point(), which hands the CPU to the waiting thread(s) of
 * strictly higher priority and takes it back once they are done.
 *
 * Who sets the flag: a thread that wants the CPU and has a better priority than
 * the owner, once the owner has held the baton for g_preempt_us. It does so
 * from its own wait for the baton (a timed wait), so there is no watcher thread.
 * Who may not be preempted: a thread with interrupts masked, inside a callback
 * or an interrupt handler or any other host-to-guest call but the thread's own
 * entry (those run inside a firmware call, with HLE state half-way), the boot
 * thread (the host's loop), and every thread under EMOTIONALSENSE_CLOCK=virtual
 * (the deterministic runs must not change). EMOTIONALSENSE_PREEMPT=0 turns it off;
 * EMOTIONALSENSE_PREEMPT_US=<us> is the hold limit (default 3000). */
volatile int psp_preempt_req;
static int              g_preempt_on;
static uint64_t         g_preempt_us = 3000;
static psp_thread      *g_baton_owner;     /* who holds the baton (NULL: unknown) */
static uint64_t         g_owner_since_us;  /* when it took it (only kept while g_track_hold) */
static int              g_track_hold;      /* preemption on, or the perf log on */
static uint64_t         g_preempts, g_preempt_skips;
static uint64_t         g_skip_intr, g_skip_cb, g_skip_call;   /* why a preemption point declined (perf log) */

/* A waiter's priority for the purpose of preempting: the boot thread is the
 * host's loop, not a guest thread, and never triggers a preemption. */
static int waiter_prio(const psp_thread *t) {
    return t == &g_thread[MAX_THREADS - 1] ? 0x7fffffff : (int)t->priority;
}

/* g_baton_m held; the caller has just set g_baton_owned. */
static void baton_owner_set_locked(void) {
    g_baton_owner = g_tls_me;
    if (g_track_hold) g_owner_since_us = host_deadline_us();
    if (psp_perf_on) psp_hle_perf_took_cpu();
}

/* g_baton_m held. The baton is free: tell the one thread that will take it,
 * and the parkers that may now be able to run. */
static void hold_note_locked(uint64_t us);
static uint64_t g_hold_note_us = 30000;   /* EMOTIONALSENSE_HOLD_NOTE_MS */

static void baton_free_locked(void) {
    if (psp_perf_on && g_baton_owned) {
        const uint64_t us = host_deadline_us() - g_owner_since_us;
        psp_perf_hold(us);
        if (us >= g_hold_note_us) hold_note_locked(us);
    }
    g_baton_owned = 0;
    if (g_baton_targeted) {
        if (g_acq_sleepers) host_cond_signal(&g_baton_cv);
        if (g_ho_sleepers) host_cond_broadcast(&g_ho_cv);
    } else if (g_acq_sleepers + g_ho_sleepers) {
        host_cond_broadcast(&g_baton_cv);
    }
}

/* The condition a handover waiter sleeps on. */
static host_cond *ho_cv(void) { return g_baton_targeted ? &g_ho_cv : &g_baton_cv; }

/* g_baton_m held; `me` is waiting for the CPU (in baton_wait_free_locked or in a
 * park's handover wait). Returns when to look again, 0 if never: with
 * preemption on the wait is always timed, because the owner may change while we
 * sleep (a park that takes the baton back does not wake the waiters), so "is the
 * owner worse than me, and has it held long enough" is asked again every
 * g_preempt_us. If so, this is where the owner is asked to yield. */
static uint64_t preempt_arm_locked(psp_thread *me) {
    if (!g_preempt_on || !me || waiter_prio(me) == 0x7fffffff) return 0;
    uint64_t now = host_deadline_us(), dl = now + g_preempt_us;
    if (g_baton_owned && g_baton_owner && waiter_prio(me) < (int)g_baton_owner->priority) {
        uint64_t due = g_owner_since_us + g_preempt_us;
        if (now >= due) { __atomic_store_n(&psp_preempt_req, 1, __ATOMIC_RELAXED); }
        else if (due < dl) dl = due;
    }
    return dl;
}

/* g_baton_m held. Sleep until the baton is free (and it is ours to take). If we
 * have a better priority than the owner, the sleep is timed: when the owner has
 * held the baton for g_preempt_us the wait asks it to yield (psp_preempt_req) and
 * asks again every g_preempt_us until it does. */
static void baton_wait_free_locked(void) {
    psp_thread *me = g_tls_me;
    if (me) me->wants_cpu = 1;
    while (g_baton_owned) {
        uint64_t dl = preempt_arm_locked(me);
        g_acq_sleepers++;
        if (dl) host_cond_until(&g_baton_cv, &g_baton_m, dl);
        else    host_cond_wait(&g_baton_cv, &g_baton_m);
        g_acq_sleepers--;
        if (psp_perf_on) { psp_perf_count(PSP_PERF_BATON_WAKE); if (g_baton_owned) psp_perf_count(PSP_PERF_BATON_USELESS); }
    }
    if (me) me->wants_cpu = 0;
}

static void baton_acquire(void) {
    if (g_tls_depth > 0) { g_tls_depth++; return; }   /* already ours */
    host_mutex_lock(&g_baton_m);
    g_baton_waiters++;
    baton_wait_free_locked();
    g_baton_waiters--;
    g_baton_owned = 1;
    baton_owner_set_locked();
    g_baton_takes++;
    g_tls_depth = 1;
    g_switches++;
    if (psp_perf_on) psp_hle_perf_note(0);
    /* Whoever is holding a park open for a handover has just got what it was
     * waiting for. (Targeted mode: nothing to tell, the baton is taken, so a
     * parker waiting for "nobody wants the CPU" still has to wait.) */
    if (!g_baton_targeted && (g_acq_sleepers + g_ho_sleepers)) host_cond_broadcast(&g_baton_cv);
    TRACE_SCHED("acquired\n");
    host_mutex_unlock(&g_baton_m);
}

static void baton_release(void) {
    if (g_tls_depth == 0) return;
    if (--g_tls_depth) return;
    host_mutex_lock(&g_baton_m);
    baton_free_locked();
    TRACE_SCHED("release\n");
    host_mutex_unlock(&g_baton_m);
}

/* Is anyone waiting for the CPU? Two shapes, and both are certain to take it:
 * a thread that has been started and has never run, and a host thread already
 * sitting in baton_acquire. Neither is waiting for anything else, so a parker
 * that lets them go first cannot be left waiting for an event that never
 * comes. */
static int cpu_wanted_locked(void) {
    /* Guest records may change while another guest owns the CPU. Do not
     * inspect them until the baton is free (all mutations then happen-before
     * this lock acquisition). */
    if (g_baton_owned || g_baton_waiters > 0) return 1;
    for (int i = 0; i < MAX_THREADS; i++)
        if (g_thread[i].used && g_thread[i].cpu_pending) return 1;
    return 0;
}

/* The handover: what "a park gives the CPU away" has to mean.
 *
 * Releasing the baton and taking it straight back makes the handover a race
 * with the host's own scheduler -- and the host's scheduler is free to run the
 * parking thread first. Measured, and it is why this exists: a thread started
 * just before a delay had not been scheduled yet when the delay ended (the park
 * waits REAL_TICK_US of *host* time for a wakeup that a delay never gets), so
 * the delay returned before the thread it was supposed to let through had run.
 * A guest never sees that: on one core a started thread of equal priority runs.
 * The starter's own test flaked about one run in ten on it.
 *
 * So the CPU is not taken back while someone wants it. Bounded anyway, and it
 * says so when the bound is reached: the alternative to a capped wait is a run
 * with nothing in it, and a wait that gives up has to be distinguishable from a
 * wait that was never needed. In practice this resolves in microseconds --
 * the thread it waits for is already blocked on the baton. */
#define HANDOVER_CAP_US 20000    /* 20 ms of host time */
static int handover_wait_locked(void) {
    uint64_t dl = host_deadline_us() + HANDOVER_CAP_US;

    psp_thread *me = g_tls_me;
    int expired = 0;

    if (psp_perf_on) psp_perf_count(PSP_PERF_HANDOVER_WAIT);
    if (me) me->wants_cpu = 1;       /* a parker coming back is ready: it may ask the owner to yield */
    while (cpu_wanted_locked()) {
        uint64_t arm = preempt_arm_locked(me), until = arm && arm < dl ? arm : dl;
        g_ho_sleepers++;
        int timed_out = host_cond_until(ho_cv(), &g_baton_m, until);
        g_ho_sleepers--;
        if (timed_out && host_deadline_us() >= dl) { expired = 1; break; }
    }
    if (me) me->wants_cpu = 0;
    return expired;
}

/* Give the CPU away and wait to be woken, or for `real_us` of host time
 * while advancing virtual time by `timeout_us`.
 *
 * Returns 1 if a wakeup arrived, 0 if the timeout expired. */
static int park_us_timed(uint64_t timeout_us, uint64_t real_us) {
    psp_thread *t = g_tls_me;
    int depth = g_tls_depth;

    if (t) {
        t->ctx = psp_cpu;               /* this IS the context switch */
        g_current = NULL;
        host_mutex_lock(&t->wlock);
        t->waiting = 1;
        t->woken = 0;
        host_mutex_unlock(&t->wlock);
    }

    TRACE_SCHED("park enter: depth=%d t=%s\n", depth, t ? t->name : "(none)");
    uint64_t takes0 = 0;
    if (depth) {                        /* give the CPU away, however nested */
        host_mutex_lock(&g_baton_m);
        takes0 = g_baton_takes;         /* to see, below, whether anyone ran */
        baton_free_locked();
        host_mutex_unlock(&g_baton_m);
        g_tls_depth = 0;
    }

    int woken = 0;
    if (t) {
        host_mutex_lock(&t->wlock);
        if (!t->woken && real_us > 0) {
            uint64_t dl = host_deadline_us() + real_us;
            while (!t->woken) {
                if (host_cond_until(&t->wcv, &t->wlock, dl))
                    break;
            }
        }
        woken = t->woken;
        t->woken = 0;
        t->waiting = 0;
        t->wait_kind = W_NONE;
        host_mutex_unlock(&t->wlock);
    }

    if (depth) {
        host_mutex_lock(&g_baton_m);
        /* The handover, before the CPU is taken back: a started thread that has
         * never run, or a host thread already queued for the baton, goes first.
         * Without this the re-acquire below is a race with the host's scheduler
         * -- see handover_wait_locked(). */
        int handed = (g_baton_takes != takes0);   /* someone ran while we were parked */
        int expired = 0;
        if (cpu_wanted_locked()) { expired = handover_wait_locked(); handed = 1; }
        baton_wait_free_locked();
        g_baton_owned = 1;
        baton_owner_set_locked();
        g_switches++;
        host_mutex_unlock(&g_baton_m);
        g_tls_depth = depth;
        if (psp_perf_on) {
            psp_perf_count(PSP_PERF_PARK);
            psp_hle_perf_note(0);
            if (t && !woken && real_us > 0) { psp_perf_count(PSP_PERF_PARK_TIMEOUT); psp_hle_perf_note(1); }
        }
        if (handed) g_handovers++;
        if (expired && g_handovers_expired++ == 0)
            psp_log("psprecomp: CPU handover exceeded %d ms; further expiries are counted\n",
                    HANDOVER_CAP_US / 1000);
    }

    if (timeout_us) g_vtime_us += timeout_us;
    g_parks++;
    if (t) { t->parks++; psp_cpu = t->ctx; g_current = t; }
    TRACE_SCHED("park done: %s woken=%d\n", t ? t->name : "(none)", woken);
    return woken;
}

/* A thread of strictly better priority than `me` is ready (g_baton_m held):
 * waiting for the CPU, or started and never run. */
static int better_waiter_locked(const psp_thread *me) {
    for (int i = 0; i < MAX_THREADS; i++) {
        const psp_thread *w = &g_thread[i];
        if (!w->used || w == me) continue;
        if ((w->wants_cpu || w->cpu_pending) && waiter_prio(w) < (int)me->priority) return 1;
    }
    return 0;
}

/* Perf log: a hold of the baton long enough to starve the sound threads (70 ms of audio ring). Who held it,
 * the firmware call it let go in and how long of the hold was spent inside that call (host code: no loop
 * back-edge of the game to preempt at), and the best priority waiting for the CPU at that moment. The
 * caller is the owner (baton_free_locked runs on the thread that lets go). Capped at 500 lines; the
 * threshold is EMOTIONALSENSE_HOLD_NOTE_MS (default 30). */
static void hold_note_locked(uint64_t us) {
    static int lines;
    if (lines >= 500) return;
    lines++;
    const psp_thread *o = g_baton_owner;
    int best = 0x7fffffff;
    for (int i = 0; i < MAX_THREADS; i++) {
        const psp_thread *w = &g_thread[i];
        if (w->used && w != o && (w->wants_cpu || w->cpu_pending) && waiter_prio(w) < best) best = waiter_prio(w);
    }
    uint64_t in_call = 0, long_us = 0;
    const char *call = psp_hle_perf_cur(&in_call);
    const char *longest = psp_hle_perf_longest(&long_us);
    char wb[16];
    if (best == 0x7fffffff) snprintf(wb, sizeof wb, "none"); else snprintf(wb, sizeof wb, "0x%x", (unsigned)best);
    psp_perf_note("hold: %.1f ms by %s prio 0x%x vb %llu, let go in %s after %.1f ms in it, longest call %s %.1f ms, best waiter %s, preempt skips %llu (intr %llu cb %llu call %llu)\n",
                  (double)us / 1000.0, o ? (o == &g_thread[MAX_THREADS - 1] ? "boot(host)" : o->name) : "?",
                  o ? (unsigned)o->priority : 0u, (unsigned long long)psp_display_vblanks(), call,
                  (double)in_call / 1000.0, longest, (double)long_us / 1000.0, wb, (unsigned long long)g_preempt_skips,
                  (unsigned long long)g_skip_intr, (unsigned long long)g_skip_cb, (unsigned long long)g_skip_call);
}

static void check_terminated(void);

/* The loop back-edge of generated code, with psp_preempt_req set. */
void psp_preempt_point(void) {
    __atomic_store_n(&psp_preempt_req, 0, __ATOMIC_RELAXED);
    psp_thread *t = g_tls_me;
    check_terminated();   /* psp_threadman_shutdown: a thread that computes without calling the firmware leaves here */
    if (!g_preempt_on || !t || g_tls_depth <= 0 || t == &g_thread[MAX_THREADS - 1]) return;
    if (g_tls_intr_depth > 0 || g_cb_delivering || psp_intr_delivering() || psp_host_call_depth() > 1) {
        g_preempt_skips++;
        if (g_tls_intr_depth > 0 || psp_intr_delivering()) g_skip_intr++;
        else if (g_cb_delivering) g_skip_cb++;
        else g_skip_call++;
        return;
    }
    int depth = g_tls_depth;
    host_mutex_lock(&g_baton_m);
    if (!better_waiter_locked(t)) { host_mutex_unlock(&g_baton_m); return; }

    t->ctx = psp_cpu;                   /* the context switch, as in a park */
    g_current = NULL;
    baton_free_locked();
    g_tls_depth = 0;
    TRACE_SCHED("preempt: %s\n", t->name);

    /* Take the CPU back once nobody better wants it and the baton is free. Until
     * then the better thread runs; the cap is the handover's, and it is only a
     * guard against a thread that never lets go. */
    uint64_t dl = host_deadline_us() + HANDOVER_CAP_US;
    while (g_baton_owned || better_waiter_locked(t)) {
        g_ho_sleepers++;
        int to = host_cond_until(ho_cv(), &g_baton_m, dl);
        g_ho_sleepers--;
        if (to) break;
    }
    baton_wait_free_locked();
    g_baton_owned = 1;
    baton_owner_set_locked();
    g_switches++;
    host_mutex_unlock(&g_baton_m);
    g_tls_depth = depth;
    psp_cpu = t->ctx;
    g_current = t;
    g_preempts++;
    g_handovers++;
    if (psp_perf_on) psp_perf_count(PSP_PERF_PREEMPT);
}

/* ---- long host work without the CPU -------------------------------------
 *
 * A firmware call that does long host work which touches no guest thread
 * state -- the GE running a display list, the renderer presenting, a file
 * read -- lets the
 * other guest threads run meanwhile, as the PSP's GE runs beside its CPU: on a
 * phone a title screen's lists took 50-60 ms, and with the CPU held the sound
 * threads starved and the music broke up. The caller stays inside its call
 * until the work is done and then takes the CPU back like any waiting thread.
 * The work must not read or write psp_cpu (another thread's registers are
 * there meanwhile) and must hold its own lock against the other callers (the
 * GE lock, the IO lock). Kept (returns 0) where a preemption would be: inside an interrupt
 * handler, a callback or a nested host call, on the boot thread, and under
 * EMOTIONALSENSE_CLOCK=virtual. EMOTIONALSENSE_HOST_WORK=0 turns it off. */
int psp_threadman_host_work_begin(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("EMOTIONALSENSE_HOST_WORK");
        on = !g_clock_virtual && !(e && e[0] == '0');
    }
    psp_thread *t = g_tls_me;
    if (!on || !t || g_tls_depth <= 0 || t == &g_thread[MAX_THREADS - 1]) return 0;
    if (g_tls_intr_depth > 0 || g_cb_delivering || psp_intr_delivering() || psp_host_call_depth() > 1) return 0;
    const int depth = g_tls_depth;
    host_mutex_lock(&g_baton_m);
    t->ctx = psp_cpu;                   /* the context switch, as in a park */
    g_current = NULL;
    baton_free_locked();
    g_tls_depth = 0;
    host_mutex_unlock(&g_baton_m);
    return depth;
}

void psp_threadman_host_work_end(int token) {
    if (token <= 0) return;
    psp_thread *t = g_tls_me;
    host_mutex_lock(&g_baton_m);
    baton_wait_free_locked();
    g_baton_owned = 1;
    baton_owner_set_locked();
    g_switches++;
    host_mutex_unlock(&g_baton_m);
    g_tls_depth = token;
    psp_cpu = t->ctx;
    g_current = t;
}

static int park_us(uint64_t timeout_us) {
    /* Virtual mode must not wait on the host clock: a real 400 us per park is
     * what made two runs differ by a frame. */
    uint64_t real = g_clock_virtual ? 0
                   : (timeout_us < REAL_TICK_US ? timeout_us : REAL_TICK_US);
    return park_us_timed(timeout_us, real);
}

#else
void psp_preempt_point(void) { psp_preempt_req = 0; }
int psp_threadman_host_work_begin(void) { return 0; }
void psp_threadman_host_work_end(int token) { (void)token; }
/* Inline mode has no host threads and never waits in real time. */
static int park_us(uint64_t timeout_us) {
    g_vtime_us += timeout_us;
    return 0;
}
#endif

static void trace_sched_enable(void) {
    const char *v = getenv("PSPRECOMP_TRACE_SCHED");
    g_trace_sched = v && v[0] == '1';
}

#if PSPRECOMP_REAL_THREADS
static void wake_thread(psp_thread *t) {
    if (!t->wlock_ready) return;
    host_mutex_lock(&t->wlock);
    t->woken = 1;
    host_cond_signal(&t->wcv);
    host_mutex_unlock(&t->wlock);
}

/* Wake everyone parked on `kind`. Called by whoever holds the baton, from the
 * call that changes the state they are waiting on. */
static void wake_waiters(int kind) {
    for (int i = 0; i < MAX_THREADS; i++) {
        psp_thread *t = &g_thread[i];
        if (!t->used || !t->wlock_ready) continue;
        host_mutex_lock(&t->wlock);
        int hit = t->waiting && t->wait_kind == kind;
        host_mutex_unlock(&t->wlock);
        if (hit) wake_thread(t);
    }
}

#else
static void wake_thread(psp_thread *t) { (void)t; }
static void wake_waiters(int kind) { (void)kind; }
#endif

/* Every park used by a wait goes through here, so that "time passes, another
 * thread runs, an interrupt may be delivered" is one thing rather than five
 * copies of it. */
static void check_terminated(void);

static void park_for(int kind, uint64_t timeout_us) {
    check_terminated();
    psp_thread *t = g_tls_me;

#if PSPRECOMP_REAL_THREADS
    if (t) {
        host_mutex_lock(&t->wlock);
        t->wait_kind = kind;
        host_mutex_unlock(&t->wlock);
        if (t->parks < 2)
            psp_log("thread %u parks  : %s (virtual time %llu us)\n",
                    t->uid, wait_name(kind), (unsigned long long)g_vtime_us);
        t->last_wait_kind = (uint32_t)kind;
    }
#else
    (void)t; (void)kind;
#endif
    park_us(timeout_us);
    check_terminated();
}

/* ================================ public ================================= */

static void boot_record(void);

void psp_threadman_reset(void) {
#if PSPRECOMP_REAL_THREADS
    /* Reset is a quiescent-host operation, not asynchronous cancellation.
     * Never overwrite a live thread's locks or free memory it can still use. */
    for (int i = 0; i < MAX_THREADS - 1; i++) {
        if (g_thread[i].host_live) {
            psp_log_puts("psprecomp: reset requires all guest threads to have ended\n");
            abort();
        }
        if (g_thread[i].host_joinable) host_thread_join(g_thread[i].host);
    }
    for (int i = 0; i < MAX_THREADS; i++) {
        if (g_thread[i].wlock_ready) {
            host_cond_destroy(&g_thread[i].wcv);
            host_mutex_destroy(&g_thread[i].wlock);
        }
    }
#endif
    g_tls_me = NULL;
    g_current = NULL;
    memset(g_thread, 0, sizeof g_thread);
    memset(g_sema, 0, sizeof g_sema);
    memset(g_flag, 0, sizeof g_flag);
    memset(g_cb, 0, sizeof g_cb);
    g_cb_deliveries = 0;
    g_cb_unresolved = 0;
    g_cb_unresolved_logged = 0;
    g_cb_deliver_deferred = 0;
    g_cb_delivering = 0;
    memset(g_vpl, 0, sizeof g_vpl);
    g_next_uid = UID_BASE;
    g_switches = 0;
    g_parks = 0;
    g_wait_gaveup = 0;
    g_handovers = 0;
    g_handovers_expired = 0;
    g_vtime_us = 0;
    /* A PSP reports microseconds since boot, not wall clock. A wall-clock
     * sized value overflows the int32 truncation in games that convert it to
     * float seconds (DJMAX P3's scene fade-in then never fires). */
    g_frame_t0_us = 0;
    g_frame_index = 0;
    g_fps_init = 0;
    g_frame_num = 1001000ull;
    g_frame_den = 60;

#if PSPRECOMP_REAL_THREADS
    /* The caller is running the module entry: it holds the CPU from here. */
    {
        const char *b = getenv("EMOTIONALSENSE_BATON");
        g_baton_targeted = b && !strcmp(b, "targeted");
    }
    host_mutex_lock(&g_baton_m);
    g_baton_owned = 1;
    host_mutex_unlock(&g_baton_m);
    g_baton_waiters = 0;
    g_baton_takes = 0;
    g_preempts = g_preempt_skips = 0;
    psp_preempt_req = 0;
#endif
    g_tls_depth = 1;
    g_created = g_started = 0;
    g_tls_intr_depth = 0;

    boot_record();
#if PSPRECOMP_REAL_THREADS
    host_mutex_lock(&g_baton_m);
    baton_owner_set_locked();           /* the boot thread */
    host_mutex_unlock(&g_baton_m);
#endif
}

void psp_threadman_init(void) {
#if PSPRECOMP_REAL_THREADS
    host_timer_init();
#endif
    const char *clk = getenv("EMOTIONALSENSE_CLOCK");
    g_clock_virtual = clk && !strcmp(clk, "virtual");
    g_boot_mono_us = mono_us();
#if PSPRECOMP_REAL_THREADS
    {
        const char *pe = getenv("EMOTIONALSENSE_PREEMPT");
        g_preempt_on = !g_clock_virtual && !(pe && pe[0] == '0');
        const char *pu = getenv("EMOTIONALSENSE_PREEMPT_US");
        if (pu && *pu) { long n = atol(pu); if (n >= 200 && n <= 100000) g_preempt_us = (uint64_t)n; }
        const char *hn = getenv("EMOTIONALSENSE_HOLD_NOTE_MS");
        if (hn && *hn) { long n = atol(hn); if (n >= 1 && n <= 10000) g_hold_note_us = (uint64_t)n * 1000u; }
        g_track_hold = 1;   /* one clock read per acquisition; the perf log may start later */
    }
#endif
    psp_threadman_reset();
    trace_sched_enable();
}

/* Delivers the deferred work every wait point owes the guest: an interrupt, and
 * the callbacks this thread has pending. Defined with the callbacks, below. */
static void deliver_tick(void);

/* A record for the host thread running the module entry, so that "who am I"
 * and "what is the CPU doing" have answers before any guest thread exists. */
static void boot_record(void) {
    psp_thread *t = &g_thread[MAX_THREADS - 1];
    t->uid = UID_BASE - 1;
    snprintf(t->name, sizeof t->name, "boot");
    t->state = TH_RUNNING;
    t->used = 1;

#if PSPRECOMP_REAL_THREADS
    host_mutex_init(&t->wlock);
    host_cond_init(&t->wcv);
    t->wlock_ready = 1;
#endif
    g_tls_me = t;
    g_current = t;
    psp_platform_boost_thread("boot");
}

/* Hand the CPU over without blocking on anything. A frame wait is the usual
 * caller: it is the guest saying "let a frame pass", which on one core means
 * "let the others run". */
/* EMOTIONALSENSE_HOST_TICK_US=<us> (experimental, off by default, 400..5000): how long the
 * host's main loop really waits between its hooks (the game host's per-slice
 * work: speed, buttons, fever, score). Default is the 400 us tick, about 2,100
 * wakeups a second. See min_delay_us for the reason this exists. The Metro host
 * sets 2000 for itself (game/host.c), leaving the P3 on the old default. */
static uint64_t host_tick_us(void) {
    static int init;
    static uint64_t v = REAL_TICK_US;
    if (!init) {
        init = 1;
        const char *e = getenv("EMOTIONALSENSE_HOST_TICK_US");
        if (e && *e) { long n = atol(e); if (n >= (long)REAL_TICK_US && n <= 5000) v = (uint64_t)n; }
    }
    return v;
}

void psp_threadman_yield(void) {
#if PSPRECOMP_REAL_THREADS
    uint64_t real = host_tick_us();
    if (real != REAL_TICK_US && !g_clock_virtual) {
        check_terminated();
        psp_thread *t = g_tls_me;
        if (t) {
            host_mutex_lock(&t->wlock);
            t->wait_kind = W_DELAY;
            host_mutex_unlock(&t->wlock);
            t->last_wait_kind = (uint32_t)W_DELAY;
        }
        park_us_timed(TICK_US, real);
        check_terminated();
        return;
    }
#endif
    park_for(W_DELAY, TICK_US);
}

/* Wait `us` of *host* time with the CPU handed to the other guest threads.
 * Unlike psp_threadman_delay (virtual time, at most REAL_TICK_US of real wait
 * per tick) this really lasts `us`, which is what paces blocking audio. */
/* Ends every guest thread and joins its host thread (the module is about to be unloaded). Runs on the boot thread, which holds the
 * baton: each pass hands it over so the others can reach their next park, see `terminated` and unwind. Returns how many would not end. */
int psp_threadman_shutdown(void) {
#if PSPRECOMP_REAL_THREADS
    const uint64_t t0 = mono_us();
    int live = 0;
    for (;;) {
        live = 0;
        for (int i = 0; i < MAX_THREADS - 1; i++) {
            psp_thread *t = &g_thread[i];
            if (!t->host_live) continue;
            live++;
            t->terminated = 1;
            wake_thread(t);
        }
        wake_waiters(W_THREAD_END);
        if (!live || mono_us() - t0 > 5000000u) break;
        __atomic_store_n(&psp_preempt_req, 1, __ATOMIC_RELAXED);   /* the owner may be in a loop that never parks: its next back-edge sees `terminated` */
        psp_threadman_yield();
    }
    for (int i = 0; i < MAX_THREADS - 1; i++)
        if (!g_thread[i].host_live && g_thread[i].host_joinable) { host_thread_join(g_thread[i].host); g_thread[i].host_joinable = 0; }
    return live;
#else
    return 0;
#endif
}

void psp_threadman_sleep_real(uint64_t us) {
    if (!us) return;
#if PSPRECOMP_REAL_THREADS
    check_terminated();
    if (g_clock_virtual) {
        /* The frame wait owns the virtual clock: a sleep only hands the CPU
         * over. Advancing it here too made the audio thread and the frame
         * wait both add time, so the guest clock ran several times too fast. */
        park_us_timed(0, 0);
        check_terminated();
        return;
    }
    park_us_timed(us, us);
    check_terminated();
#else
    psp_threadman_delay(us);
#endif
}

/* A wait the guest times itself: in virtual mode advance the clock by exactly
 * `us` without a handover, so the other threads' waits cannot inflate the
 * measurement. Used by the UMD ioctls the disc check times. */
void psp_threadman_sleep_exact(uint64_t us) {
    if (!us) return;
#if PSPRECOMP_REAL_THREADS
    if (g_clock_virtual) { g_vtime_us += us; return; }
#endif
    psp_threadman_sleep_real(us);
}

static HOST_TLS uint64_t g_tls_frame_exit_us;   /* when this thread's last frame wait ended */

void psp_threadman_frame_wait(void) {
    deliver_tick();
    frame_pacing_init_if_needed();

    uint64_t wait_real_us = 0;
    if (g_frame_num && !g_clock_virtual) {
        uint64_t now = mono_us();
        if (g_frame_t0_us == 0) g_frame_t0_us = now;
        uint64_t dl = g_frame_t0_us + (g_frame_index + 1) * g_frame_num / g_frame_den;
        if (now > dl + 100000ull) {
            /* Severe lag: restart the timeline instead of trying to catch up. */
            g_frame_t0_us = now;
            g_frame_index = 0;
            dl = now + g_frame_num / g_frame_den;
        }
        g_frame_index++;
        if (dl > now) wait_real_us = dl - now;
    } else {
        wait_real_us = g_clock_virtual ? 0 : REAL_TICK_US;
    }

    check_terminated();
    /* How long this thread worked since its last frame wait ended: what the
     * Android performance hint wants to know (src/platform.c). */
    if (g_tls_frame_exit_us && !g_clock_virtual)
        psp_platform_frame_work((mono_us() - g_tls_frame_exit_us) * 1000u);
    psp_thread *t = g_tls_me;
#if PSPRECOMP_REAL_THREADS
    if (t) {
        host_mutex_lock(&t->wlock);
        t->wait_kind = W_DELAY;
        host_mutex_unlock(&t->wlock);
        t->last_wait_kind = (uint32_t)W_DELAY;
    }
    park_us_timed(FRAME_US, wait_real_us);
#else
    park_us(FRAME_US);
#endif
    g_tls_frame_exit_us = mono_us();
    check_terminated();
}

/* The guest threads that parked most since the last call (n at most): "name#uid=parks ...". */
void psp_threadman_perf_threads(char *out, size_t cap, int n) {
    static uint64_t snap[MAX_THREADS];
    uint64_t d[MAX_THREADS];
    size_t k = 0;
    out[0] = 0;
    for (int i = 0; i < MAX_THREADS; i++) {
        uint64_t p = g_thread[i].used ? g_thread[i].parks : 0;
        d[i] = p >= snap[i] ? p - snap[i] : p;
        snap[i] = p;
    }
    for (int r = 0; r < n; r++) {
        int best = -1;
        for (int i = 0; i < MAX_THREADS; i++) if (d[i] && (best < 0 || d[i] > d[best])) best = i;
        if (best < 0) break;
        int w = snprintf(out + k, cap - k, "%s%s#%u=%llu", r ? " " : "", g_thread[best].name, g_thread[best].uid,
                         (unsigned long long)d[best]);
        if (w < 0 || (size_t)w >= cap - k) break;
        k += (size_t)w;
        d[best] = 0;
    }
}

uint64_t psp_threadman_switches(void) { return g_switches; }
uint64_t psp_threadman_parks(void)    { return g_parks; }
uint64_t psp_threadman_vtime_us(void) { return g_vtime_us; }
int psp_threadman_clock_virtual(void) { return g_clock_virtual; }
uint32_t psp_threadman_current_uid(void) { return g_tls_me ? g_tls_me->uid : 0; }
const char *psp_threadman_current_name(void) { return g_tls_me ? g_tls_me->name : ""; }
/* Parks after which another thread had run -- either it took the CPU while this
 * one was parked, or the park waited for it before taking the CPU back -- and
 * the parks that gave up before the thread they waited for was scheduled. The
 * second number is the interesting one when it is not zero: it means the guest
 * did not get the handover it was promised. */
uint64_t psp_threadman_handovers(void)         { return g_handovers; }
uint64_t psp_threadman_handover_expired(void)  { return g_handovers_expired; }

void psp_threadman_dump(FILE *out) {
    fprintf(out, "CPU               : %s\n",
            g_current ? g_current->name : "(none)");
    for (int i = 0; i < MAX_THREADS; i++) {
        psp_thread *t = &g_thread[i];
        if (!t->used) continue;
#if PSPRECOMP_REAL_THREADS
        host_mutex_lock(&t->wlock);
#endif
        const char *wait = t->waiting ? wait_name(t->wait_kind) : "on CPU";
#if PSPRECOMP_REAL_THREADS
        host_mutex_unlock(&t->wlock);
#endif
        fprintf(out, "  thread %u %-16s %-9s %s, parks %llu, wakeups %llu%s\n",
                t->uid, t->name,
                t->state == TH_RUNNING ? "running" :
                t->state == TH_SUSPENDED ? "suspended" :
                t->state == TH_READY ? "ready" : "dormant",
                wait,
                (unsigned long long)t->parks,
                (unsigned long long)t->wakeups,
                t->exited ? ", exited" : "");
    }
}

/* ---- interrupt masking --------------------------------------------------- */

/* Per-thread, because a critical section belongs to the thread that opened it.
 * The cookie is the previous state, which is what the guest passes back to
 * ResumeIntr -- and which is why resuming a nested suspend does not enable
 * interrupts. */

int psp_threadman_intr_suspend(void) {
    int was = g_tls_intr_depth == 0;
    g_tls_intr_depth++;
    return was;
}

void psp_threadman_intr_resume(uint32_t cookie) {
    if (g_tls_intr_depth > 0) g_tls_intr_depth--;
    if (cookie) g_tls_intr_depth = 0;
}

int psp_threadman_intr_disabled(void) { return g_tls_intr_depth > 0; }

/* ---- threads ------------------------------------------------------------- */

/* Threads are few per run, so every one is named rather than counted silently:
 * "was the worker ever started?" is the question that decides whether a wait
 * can end at all, and a driver that only reports a total cannot answer it. */

static psp_thread *find_thread(uint32_t id) {
    for (int i = 0; i < MAX_THREADS; i++)
        if (g_thread[i].used && g_thread[i].uid == id) return &g_thread[i];
    return NULL;
}

static void thread_unwind(psp_thread *t, uint32_t status) {
    if (!t || !t->unwind_set) return;      /* not a started thread: nothing to unwind */
    while (t->end_waits) {
        t->end_waits->t->end_waiters--;
        t->end_waits = t->end_waits->prev;
    }
    t->exit_status = status;
    longjmp(t->unwind, 1);
}

/* A thread another thread has terminated never returns to the guest: this is
 * the only place the kill can be noticed, because nothing preempts a running
 * body. Called after every park. */
static void check_terminated(void) {
    if (g_tls_me && g_tls_me->terminated)
        thread_unwind(g_tls_me, SCE_KERNEL_ERROR_THREAD_TERMINATED);
}

/* ---- the shape of every guest wait --------------------------------------- */

/* How long an *unbounded* guest wait waits before it is reported. The guest's
 * own timeout is honoured exactly. A wait with none never times out on
 * hardware, and code relies on that: WTF's sound thread waits forever on its
 * request queue and does not check the result, so a timeout here made it
 * process an empty request and open a file named NULL.
 *
 * So, under real threads, an unbounded wait keeps waiting while any other guest
 * thread is alive to satisfy it, and says so once after this many ticks. Only a
 * waiter with no other live thread -- nothing could ever wake it -- gives up
 * with a timeout, so that a run that cannot progress ends in a report naming
 * what it waited for. A deadlock between live threads is the host's watchdog's
 * to report. */
#define WAIT_TICKS_MAX 500

#if PSPRECOMP_REAL_THREADS
static int others_alive(void) {
    for (int i = 0; i < MAX_THREADS; i++)
        if (&g_thread[i] != g_tls_me && g_thread[i].host_live && !g_thread[i].exited)
            return 1;
    return 0;
}
#endif

static uint64_t g_wait_long;          /* long waits reported, real threads */

static void warn_wait(const char *what, const char *name) {
#if !PSPRECOMP_REAL_THREADS
    if (g_wait_gaveup++ == 0)
        psp_log("psprecomp: %s would block in inline mode; returning timeout\n", what);
    (void)name;
#else
    if (g_wait_gaveup < 8)
        psp_log(
                "psprecomp: %s%s%s waited %llu ticks with nothing to wake it,"
                " returning a timeout.\n",
                what, (name && name[0]) ? " '" : "", (name && name[0]) ? name : "",
                (unsigned long long)WAIT_TICKS_MAX);
    g_wait_gaveup++;
#endif
}

/* Re-check the condition, deliver an interrupt, park for a tick -- until the
 * condition holds, the guest's timeout expires, or the cap above is reached.
 * One copy, so that all three of those are true of every wait. */
static uint32_t wait_loop(int (*ready)(void *), void *ctx, uint64_t timeout_us,
                          int kind, const char *what, const char *name) {
    uint64_t deadline = timeout_us ? g_vtime_us + timeout_us : 0;
    uint64_t ticks = 0;

    for (;;) {
        check_terminated();
        deliver_tick();
        if (ready(ctx)) return SCE_KERNEL_ERROR_OK;
#if !PSPRECOMP_REAL_THREADS
        /* No other guest can make progress while this inline call is active. */
        warn_wait(what, name);
        return SCE_KERNEL_ERROR_WAIT_TIMEOUT;
#endif
        check_terminated();
        if (deadline && g_vtime_us >= deadline) return SCE_KERNEL_ERROR_WAIT_TIMEOUT;
        if (!deadline && ++ticks > WAIT_TICKS_MAX) {
#if PSPRECOMP_REAL_THREADS
            if (others_alive()) {
                if (ticks == WAIT_TICKS_MAX + 1 && g_wait_long++ < 8)
                    psp_log("psprecomp: %s%s%s has waited %llu ticks; still waiting,"
                            " other threads are alive\n", what,
                            (name && name[0]) ? " '" : "", (name && name[0]) ? name : "",
                            (unsigned long long)WAIT_TICKS_MAX);
            } else
#endif
            {
                warn_wait(what, name);
                return SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            }
        }
        uint64_t step = TICK_US;
        if (deadline && deadline - g_vtime_us < step) step = deadline - g_vtime_us;
        if (step == 0) step = 1;
        park_for(kind, step);
    }
}

#if PSPRECOMP_REAL_THREADS
static void *guest_thread_main(void *arg) {
    psp_thread *t = (psp_thread *)arg;

    baton_acquire();                        /* wait for our turn on the CPU */
    g_tls_me = t;
    g_current = t;
    psp_platform_boost_thread("guest");

    /* A fresh register file: a thread must not see the leftovers of whatever
     * ran before it. $sp and the o32 argument registers are the firmware's to
     * set, everything else starts at zero. */
    psp_cpu_reset();
    psp_cpu.r[PSP_REG_GP] = t->gp;          /* as the kernel does: globals are $gp-relative */
    psp_cpu.r[PSP_REG_A0] = t->arglen;
    psp_cpu.r[PSP_REG_A1] = t->argp;
    /* Stack pointer starts below the copied StartThread args (if any), 16-byte aligned,
     * with headroom so a callee storing below $sp cannot run off the end. */
    uint32_t sp_top = (t->stack_base + t->stack_size - 64) & ~15u;
    if (t->arglen && t->argp >= t->stack_base && t->argp < t->stack_base + t->stack_size)
        sp_top = (t->argp - 16u) & ~15u;
    psp_cpu.r[PSP_REG_SP] = sp_top;
    psp_cpu.r[PSP_REG_RA] = 0;

    t->state = TH_RUNNING;
    /* We have the CPU: the flag that says "started, never run" is cleared by the
     * thread itself, and whoever was holding a park open for it is told. */
    host_mutex_lock(&g_baton_m);
    t->cpu_pending = 0;
    if (g_baton_targeted) { if (g_ho_sleepers) host_cond_broadcast(&g_ho_cv); }   /* "nobody wants the CPU" may hold now */
    else if (g_acq_sleepers + g_ho_sleepers) host_cond_broadcast(&g_baton_cv);
    host_mutex_unlock(&g_baton_m);
    g_started++;
    if (getenv("EMOTIONALSENSE_DEBUG_THREADS"))
        psp_log("thread %u started : entry 0x%08X\n", t->uid, t->entry);

    if (setjmp(t->unwind) == 0) {
        t->unwind_set = 1;
        check_terminated(); /* A request can arrive before our first CPU turn. */
        psp_call_from_host(t->entry);
        t->exit_status = psp_cpu.r[PSP_REG_V0];
    }
    /* Landing here with a nonzero setjmp result means the thread was unwound --
     * by ExitThread, ExitDeleteThread or TerminateThread, each of which set
     * exit_status on the way in. */
    t->unwind_set = 0;
    t->exited = 1;
    t->state = TH_DORMANT;
    /* Where it ended, not just that it did. A thread body that returns early
     * leaves the flag it was supposed to arm unset, and the address is what
     * says whether it finished or simply fell out somewhere. */
    if (getenv("EMOTIONALSENSE_DEBUG_THREADS"))
        psp_log("thread %u ended   : status 0x%08X, last fn 0x%08X\n",
                t->uid, t->exit_status, psp_trace_last());

    if (t->delete_after && t->stack_base) {
        psp_sysmem_release(t->stack_base);
        t->stack_base = 0;
    }
    g_current = NULL;
    g_tls_me = NULL;
    wake_waiters(W_THREAD_END);
    t->host_live = 0;

    /* Give the CPU away for the last time and end this host thread. */
    g_tls_depth = 1;
    baton_release();
    return NULL;
}

#endif

/* The departing host must never publish a reusable record: it still uses it
 * while releasing the baton. Reap only from another CPU owner, after joining
 * the host, and keep records pinned by a parked WaitThreadEnd caller. */
static void reap_deleted_threads(void) {
    for (int i = 0; i < MAX_THREADS - 1; i++) {
        psp_thread *t = &g_thread[i];
        if (!t->used || !t->delete_after || !t->exited || t->end_waiters) continue;
#if PSPRECOMP_REAL_THREADS
        if (t->host_live) continue;
        if (t->host_joinable) {
            host_thread_join(t->host);
            t->host_joinable = 0;
        }
        if (t->wlock_ready) {
            host_cond_destroy(&t->wcv);
            host_mutex_destroy(&t->wlock);
            t->wlock_ready = 0;
        }
#endif
        t->used = 0;
    }
}

static void hle_CreateThread(void) {
    /* (name, entry, priority, stackSize, attr, option) */
    reap_deleted_threads();
    psp_thread *t = NULL;
    for (int i = 0; i < MAX_THREADS - 1; i++)
        if (!g_thread[i].used) { t = &g_thread[i]; break; }
    if (!t) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    memset(t, 0, sizeof *t);
    psp_str(psp_arg(0), t->name, sizeof t->name);
    t->entry      = psp_arg(1);
    t->priority   = psp_arg(2);
    t->stack_size = psp_arg(3);
    t->attr       = psp_arg(4);
    t->gp         = psp_cpu.r[PSP_REG_GP];

    if (t->stack_size < 0x1000) t->stack_size = 0x1000;
    /* Stacks grow down, so allocate from the top of the heap: a stack that
     * overflows then runs into free space rather than into another block. */
    t->stack_base = psp_sysmem_alloc(t->stack_size, 1);
    if (!t->stack_base) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    t->uid = g_next_uid++;
    t->state = TH_DORMANT;
    t->exit_status = SCE_KERNEL_ERROR_DORMANT;   /* what WaitThreadEnd / GetThreadExitStatus give before it ever runs */
    t->used = 1;

#if PSPRECOMP_REAL_THREADS
    host_mutex_init(&t->wlock);
    host_cond_init(&t->wcv);
    t->wlock_ready = 1;
#endif
    g_created++;
    if (getenv("EMOTIONALSENSE_DEBUG_THREADS"))
        psp_log("thread %u created : entry 0x%08X stack %u  (%s)\n",
                t->uid, t->entry, t->stack_size, t->name);
    psp_ret(t->uid);
}

static void hle_StartThread(void) {
    /* (thid, arglen, argp) */
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
#if PSPRECOMP_REAL_THREADS
    if (t->host_live) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    if (t->host_joinable) {
        host_thread_join(t->host);
        t->host_joinable = 0;
    }
#else
    if (t->state == TH_RUNNING) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    psp_cpu_state saved = psp_cpu;
    psp_thread *prev = g_current;
    psp_thread *prev_me = g_tls_me;
    int prev_intr = g_tls_intr_depth;
    g_tls_intr_depth = 0;
    g_current = g_tls_me = t;
    psp_cpu.r[PSP_REG_A0] = psp_arg(1);
    psp_cpu.r[PSP_REG_A1] = psp_arg(2);
    psp_cpu.r[PSP_REG_SP] = (t->stack_base + t->stack_size - 64) & ~15u;
    psp_cpu.r[PSP_REG_RA] = 0;
    t->state = TH_RUNNING;
    t->exited = t->terminated = t->delete_after = 0;
    g_started++;
    if (setjmp(t->unwind) == 0) {
        t->unwind_set = 1;
        psp_call_from_host(t->entry);
        t->exit_status = psp_cpu.r[PSP_REG_V0];
    }
    t->unwind_set = 0;
    t->exited = 1;
    t->state = TH_DORMANT;
    if (t->delete_after && t->stack_base) {
        psp_sysmem_release(t->stack_base);
        t->stack_base = 0;
    }
    g_current = prev;
    g_tls_me = prev_me;
    g_tls_intr_depth = prev_intr;
    psp_cpu = saved;
    psp_ret(SCE_KERNEL_ERROR_OK);
    return;
#endif
#if PSPRECOMP_REAL_THREADS

    t->arglen = psp_arg(1);
    t->argp   = psp_arg(2);
    /* Like the real PSP kernel, copy StartThread's argument block onto the new
     * thread's stack before returning, so stack-allocated caller args stay valid. */
    if (t->arglen > 0 && t->argp && t->stack_base && t->arglen + 128u < t->stack_size) {
        uint32_t aligned = (t->arglen + 15u) & ~15u;
        uint32_t dst = (t->stack_base + t->stack_size - 64u - aligned) & ~15u;
        const void *src_p = psp_mem_ptr(t->argp, t->arglen);
        void *dst_p = psp_mem_ptr(dst, t->arglen);
        if (src_p && dst_p) {
            memcpy(dst_p, src_p, t->arglen);
            psp_mem_note_write(dst, t->arglen);
            t->argp = dst;
        }
    }
    t->state  = TH_READY;
    /* Set before the host thread exists, so a park that happens between here and
     * the new thread's first acquisition hands the CPU over instead of racing
     * for it. That window is the whole reason this flag is not just `state`. */
    t->cpu_pending = 1;

    t->exited = t->terminated = t->delete_after = 0;
    int rc = host_thread_create(&t->host, HOST_STACK_BYTES, guest_thread_main, t);
    if (rc != 0) {
        t->state = TH_DORMANT;
        t->cpu_pending = 0;
        psp_ret(SCE_KERNEL_ERROR_NO_MEMORY);
        return;
    }
    t->host_joinable = 1;
    t->host_live = 1;

    /* The whole point: the caller goes on running. The new thread waits for
     * the CPU, and gets it at the caller's next blocking call. */
    psp_ret(SCE_KERNEL_ERROR_OK);
#endif
}

static void hle_ExitThread(void) {
    uint32_t status = psp_arg(0);
    if (g_current && g_current->unwind_set) {
        thread_unwind(g_current, status);
    }
    /* Nothing to unwind to: the module called ExitThread from its entry rather
     * than from a started thread. Nothing further can run. */
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_ExitDeleteThread(void) {
    if (g_current) g_current->delete_after = 1;
    hle_ExitThread();
}

static void hle_TerminateThread(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    if (t == g_current) {                      /* firmware refuses this too */
        psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID);
        return;
    }
    t->terminated = 1;
    if (getenv("EMOTIONALSENSE_DEBUG_THREADS"))
        psp_log("thread %u terminated by %u\n", t->uid,
                g_current ? g_current->uid : 0);
    wake_thread(t);
    wake_waiters(W_THREAD_END);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_DeleteThread(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    /* A running thread keeps its stack: it is still using it. */
    if (t->state == TH_DORMANT && t->stack_base) { psp_sysmem_release(t->stack_base); t->stack_base = 0; }
#if PSPRECOMP_REAL_THREADS
    if (!t->host_live) {
        if (t->host_joinable) { host_thread_join(t->host); t->host_joinable = 0; }
        if (t->wlock_ready) {
            host_cond_destroy(&t->wcv);
            host_mutex_destroy(&t->wlock);
            t->wlock_ready = 0;
        }
        t->used = 0;
    }
#else
    if (t->state != TH_RUNNING) t->used = 0;
#endif
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* Park until `timeout_us` of virtual time have passed, delivering one
 * interrupt per tick. A bounded park is what DelayThread is; a sleep is the
 * same shape with a wakeup as its exit. */
static void park_ticks(uint64_t us, int kind) {
    uint64_t left = us ? us : TICK_US;
    if (g_clock_virtual) {
        /* One park for the whole delay. A per-tick park costs a full baton
         * round each, and in virtual time the audio thread was getting a turn
         * only every few hundred frames -- its 23 ms block took seconds of
         * guest time, so the video player waited on it forever. */
        park_for(kind, left);
        deliver_tick();
        return;
    }
    while (left) {
        uint64_t step = left < TICK_US ? left : TICK_US;
        park_for(kind, step);
        left -= step;
    }
}

/* One wait, one delivery -- the same contract as every other wait point here,
 * so a handler's call count stays a readable number rather than depending on
 * how long the guest asked to sleep. */
void psp_threadman_delay(uint64_t us) { park_ticks(us, W_DELAY); }

/* EMOTIONALSENSE_MIN_DELAY_US=<us> (experimental, off by default): a guest delay
 * shorter than this really lasts this long on the host. The DJMAX stream feeder
 * polls with sceKernelDelayThread(100), about 6,000 host wakeups a second; a
 * phone pays far more per wakeup than a PC. The guest's own clock still sees
 * the longer sleep, so this is a trade of polling rate for fewer wakeups, to be
 * measured with EMOTIONALSENSE_PERF, not a default. */
static uint64_t min_delay_us(void) {
    static int init;
    static uint64_t v;
    if (!init) {
        init = 1;
        const char *e = getenv("EMOTIONALSENSE_MIN_DELAY_US");
        if (e && *e) { long n = atol(e); v = n > 0 && n <= 5000 ? (uint64_t)n : 0; }
    }
    return v;
}

/* The stream feeder polls for data with sceKernelDelayThread(100 us); between songs it parks for 100 or 10 ms,
 * and the MainGame/Result load waits for the next poll. Cap only its long sleeps so it wakes when the data is
 * ready; the feeder's own logic still runs, and the guest clock still sees the requested time only for its polls. */
static uint64_t stream_poll_us_cfg(void) {
    static int init;
    static uint64_t v = 1000;
    if (!init) {
        init = 1;
        const char *e = getenv("EMOTIONALSENSE_STREAM_POLL_US");
        if (e && *e) { unsigned long n = strtoul(e, NULL, 10); if (n <= 5000) v = n; }
    }
    return v;
}

static void hle_DelayThread(void) {
    /* The guest clock is real now, so a delay has to cost real time too. */
    uint64_t us = psp_arg(0), floor = min_delay_us();
    const char *name = psp_threadman_current_name();
    if (name && !strncmp(name, "stream_sound_poll", 17)) {
        const uint64_t cap = stream_poll_us_cfg();
        if (cap && us > cap) us = cap;
    }
    psp_threadman_sleep_real(us && us < floor ? floor : us);
    deliver_tick();
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* sceKernelSleepThread[CB]: park until sceKernelWakeupThread.
 *
 * Capped at a tick, and that cap is the difference between a game that
 * advances and one that stops: a sleep that nothing ever wakes, inside a
 * `while (!flag) sleep();` poll, is indistinguishable from a hang -- and a
 * hang produces no evidence at all. One tick per iteration means the other
 * threads get the CPU and any interrupt handler gets to run, so what the poll
 * is waiting for can still be produced. */
static void hle_SleepThread(void) {
    psp_thread *t = g_tls_me;
    int already_woken = t && t->wakeups > 0;

    if (!already_woken) park_for(W_SLEEP, TICK_US);
    if (t && t->wakeups) t->wakeups--;      /* consume it, pending or fresh */
    deliver_tick();
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_WakeupThread(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    t->wakeups++;
    wake_thread(t);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_CancelWakeupThread(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    uint64_t had = t->wakeups;
    t->wakeups = 0;
    psp_ret((uint32_t)had);
}

/* A dormant thread (created and never started, or ended) has nothing to wait for: the PSP returns its exit status at once
 * (SCE_KERNEL_ERROR_DORMANT for one never started). The game waits on a loadThread it created but did not start, and that
 * wait used to last forever. */
static int end_reached(void *p) {
    psp_thread *t = ((struct end_ctx *)p)->t;
    return t->exited || t->state == TH_DORMANT;
}

static void wait_thread_end(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    uint32_t timeout_arg = psp_arg(1);
    uint32_t timeout = (timeout_arg >= 0x08000000u) ? psp_read32(timeout_arg) : timeout_arg;
    struct end_ctx c = { t, g_tls_me ? g_tls_me->end_waits : NULL };

    t->end_waiters++;
    if (g_tls_me) g_tls_me->end_waits = &c;
    uint32_t rc = wait_loop(end_reached, &c, timeout, W_THREAD_END,
                            "sceKernelWaitThreadEnd", t->name);
    t->end_waiters--;
    if (g_tls_me) g_tls_me->end_waits = c.prev;
    psp_ret(rc == SCE_KERNEL_ERROR_OK ? t->exit_status : rc);
}

static void hle_WaitThreadEnd(void) { wait_thread_end(); }

static void hle_GetThreadExitStatus(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    psp_ret(t->exited || t->state == TH_DORMANT ? t->exit_status : SCE_KERNEL_ERROR_NOT_DORMANT);   /* one argument: the status is the result */
}

static void hle_GetThreadId(void) { psp_ret(g_current ? g_current->uid : 0); }

static void hle_SuspendThread(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    t->state = TH_SUSPENDED;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_ResumeThread(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    t->state = TH_READY;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_ChangeThreadPriority(void) {
    psp_thread *t = find_thread(psp_arg(0));
    if (!t) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_THID); return; }
    t->priority = psp_arg(1);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_GetThreadCurrentPriority(void) {
    psp_ret(g_current ? g_current->priority : 0);
}

static void hle_ChangeCurrentThreadAttr(void) {
    if (g_current) g_current->attr = (g_current->attr & ~psp_arg(0)) | psp_arg(1);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_GetThreadStackFreeSize(void) {
    /* Real firmware walks the stack looking for the fill pattern. We do not
     * paint one, so report the whole stack: it is used for "am I close to
     * overflowing", and claiming plenty of room is the safe direction. */
    psp_thread *t = find_thread(psp_arg(0));
    psp_ret(t ? t->stack_size : (g_current ? g_current->stack_size : 0));
}

/* ---- the clock ----------------------------------------------------------- */

/* Kept ahead of the epoch the run started at, so a game that compares two
 * readings -- or against a value it stored at startup -- never sees time go
 * backwards, and so the value is in the same range a real clock would give. */
static uint64_t now_us(void) {
    return psp_clock_us();
}

static void hle_GetSystemTime(void) {
    uint32_t out = psp_arg(0);
    uint64_t us = now_us();
    if (out) {
        psp_write32(out, (uint32_t)us);
        psp_write32(out + 4, (uint32_t)(us >> 32));
    }
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_GetSystemTimeWide(void) {
    uint64_t us = now_us();
    psp_cpu.r[PSP_REG_V0] = (uint32_t)us;
    psp_cpu.r[PSP_REG_V1] = (uint32_t)(us >> 32);
}

static void hle_GetSystemTimeLow(void) {
    psp_ret((uint32_t)now_us());
}

/* ---- semaphores ---------------------------------------------------------- */

static psp_sema *find_sema(uint32_t id) {
    for (int i = 0; i < MAX_SEMAS; i++)
        if (g_sema[i].used && g_sema[i].uid == id) return &g_sema[i];
    return NULL;
}

static void hle_CreateSema(void) {
    /* (name, attr, initVal, maxVal, option) */
    psp_sema *s = NULL;
    for (int i = 0; i < MAX_SEMAS; i++) if (!g_sema[i].used) { s = &g_sema[i]; break; }
    if (!s) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    memset(s, 0, sizeof *s);
    psp_str(psp_arg(0), s->name, sizeof s->name);
    s->count     = (int32_t)psp_arg(2);
    s->max_count = (int32_t)psp_arg(3);
    s->uid = g_next_uid++;
    s->used = 1;
    psp_ret(s->uid);
}

static void hle_DeleteSema(void) {
    psp_sema *s = find_sema(psp_arg(0));
    if (!s) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    s->used = 0;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_SignalSema(void) {
    psp_sema *s = find_sema(psp_arg(0));
    if (!s) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    s->count += (int32_t)psp_arg(1);
    if (s->max_count > 0 && s->count > s->max_count) s->count = s->max_count;
    wake_waiters(W_SEMA);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

struct sema_ctx { psp_sema *s; int32_t need; };
static int sema_ready(void *p) {
    struct sema_ctx *c = (struct sema_ctx *)p;
    return c->s->count >= c->need;
}

static uint32_t take_sema(uint32_t timeout_arg) {
    psp_sema *s = find_sema(psp_arg(0));
    if (!s) return SCE_KERNEL_ERROR_UNKNOWN_UID;
    struct sema_ctx c = { s, (int32_t)psp_arg(1) };
    if (c.need < 1) c.need = 1;
    uint32_t timeout = (timeout_arg >= 0x08000000u) ? psp_read32(timeout_arg) : timeout_arg;

    uint32_t rc = wait_loop(sema_ready, &c, timeout, W_SEMA,
                            "sceKernelWaitSema", s->name);
    if (rc == SCE_KERNEL_ERROR_OK) s->count -= c.need;
    return rc;
}

static void hle_WaitSema(void)   { psp_ret(take_sema(psp_arg(2))); }

/* The poll variant never blocks: it is the whole difference, and a game that
 * switches to it must not be parked. */
static void hle_PollSema(void) {
    psp_sema *s = find_sema(psp_arg(0));
    if (!s) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    int32_t need = (int32_t)psp_arg(1);
    if (need < 1) need = 1;
    if (s->count < need) { psp_ret(SCE_KERNEL_ERROR_SEMA_ZERO); return; }
    s->count -= need;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* Cancelling a semaphore releases its waiters. They are not told they were
 * cancelled -- the count they were waiting for is what they re-test, which is
 * the part of the contract that decides whether they proceed. */
static void hle_CancelSema(void) {
    psp_sema *s = find_sema(psp_arg(0));
    if (!s) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    s->count = (int32_t)psp_arg(1);
    uint32_t out = psp_arg(2);
    if (out) psp_write32(out, 0);
    wake_waiters(W_SEMA);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* ---- event flags --------------------------------------------------------- */

#define PSP_EVENT_WAITAND   0x00
#define PSP_EVENT_WAITOR    0x01
#define PSP_EVENT_WAITCLEAR 0x20

static psp_evflag *find_flag(uint32_t id) {
    for (int i = 0; i < MAX_FLAGS; i++)
        if (g_flag[i].used && g_flag[i].uid == id) return &g_flag[i];
    return NULL;
}

static void hle_CreateEventFlag(void) {
    /* (name, attr, bits, option) */
    psp_evflag *f = NULL;
    for (int i = 0; i < MAX_FLAGS; i++) if (!g_flag[i].used) { f = &g_flag[i]; break; }
    if (!f) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    memset(f, 0, sizeof *f);
    psp_str(psp_arg(0), f->name, sizeof f->name);
    f->pattern = psp_arg(2);
    f->uid = g_next_uid++;
    f->used = 1;
    psp_ret(f->uid);
}

static void hle_DeleteEventFlag(void) {
    psp_evflag *f = find_flag(psp_arg(0));
    if (!f) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    f->used = 0;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_SetEventFlag(void) {
    psp_evflag *f = find_flag(psp_arg(0));
    if (!f) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    f->pattern |= psp_arg(1);
    wake_waiters(W_FLAG);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_ClearEventFlag(void) {
    psp_evflag *f = find_flag(psp_arg(0));
    if (!f) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    /* The argument is a mask of bits to KEEP, not bits to clear. Getting this
     * backwards leaves a game waiting on a flag that never clears. */
    f->pattern &= psp_arg(1);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

struct flag_ctx { psp_evflag *f; uint32_t bits, mode; };
static int flag_ready(void *p) {
    struct flag_ctx *c = (struct flag_ctx *)p;
    return (c->mode & PSP_EVENT_WAITOR) ? (c->f->pattern & c->bits) != 0
                                        : (c->f->pattern & c->bits) == c->bits;
}

static uint32_t wait_flag(uint32_t timeout_arg) {
    /* (evfid, bits, wait mode, outBits, timeout) */
    psp_evflag *f = find_flag(psp_arg(0));
    if (!f) return SCE_KERNEL_ERROR_UNKNOWN_UID;

    struct flag_ctx c = { f, psp_arg(1), psp_arg(2) };
    uint32_t out = psp_arg(3);
    uint32_t timeout = (timeout_arg >= 0x08000000u) ? psp_read32(timeout_arg) : timeout_arg;

    uint32_t rc = wait_loop(flag_ready, &c, timeout, W_FLAG,
                            "sceKernelWaitEventFlag", f->name);
    if (out) psp_write32(out, f->pattern);
    if (rc == SCE_KERNEL_ERROR_OK && (c.mode & PSP_EVENT_WAITCLEAR))
        f->pattern &= ~c.bits;
    return rc;
}

static void hle_WaitEventFlag(void) { psp_ret(wait_flag(psp_arg(4))); }

static void hle_PollEventFlag(void) {
    psp_evflag *f = find_flag(psp_arg(0));
    if (!f) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    struct flag_ctx c = { f, psp_arg(1), psp_arg(2) };
    uint32_t out = psp_arg(3);
    if (out) psp_write32(out, f->pattern);
    if (!flag_ready(&c)) { psp_ret(SCE_KERNEL_ERROR_EVF_COND); return; }
    if (c.mode & PSP_EVENT_WAITCLEAR) f->pattern &= ~c.bits;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_ReferEventFlagStatus(void) {
    psp_evflag *f = find_flag(psp_arg(0));
    uint32_t info = psp_arg(1);
    if (!f) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    if (info) {
        /* SceKernelEventFlagInfo: size(0), name[32](4), attr(36), initPattern(40),
         * currentPattern(44), numWaitThreads(48). */
        psp_write32(info + 0, 52);
        for (int i = 0; i < 32; i++) psp_write8(info + 4 + (uint32_t)i, (uint8_t)f->name[i]);
        psp_write32(info + 36, 0);
        psp_write32(info + 40, f->pattern);
        psp_write32(info + 44, f->pattern);
        psp_write32(info + 48, 0);
    }
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* ---- mutexes ------------------------------------------------------------- */

#define MAX_MUTEXES 128
#define PSP_MUTEX_ATTR_RECURSIVE 0x0200u

typedef struct {
    uint32_t uid;
    char     name[32];
    uint32_t attr;
    uint32_t owner;
    int32_t  count;
    int      used;
} psp_mutex;

static psp_mutex g_mutex[MAX_MUTEXES];

static psp_mutex *find_mutex(uint32_t id) {
    for (int i = 0; i < MAX_MUTEXES; i++)
        if (g_mutex[i].used && g_mutex[i].uid == id) return &g_mutex[i];
    return NULL;
}

static void hle_CreateMutex(void) {
    /* (name, attr, initCount, option) */
    psp_mutex *m = NULL;
    for (int i = 0; i < MAX_MUTEXES; i++) if (!g_mutex[i].used) { m = &g_mutex[i]; break; }
    if (!m) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }
    memset(m, 0, sizeof *m);
    psp_str(psp_arg(0), m->name, sizeof m->name);
    m->attr  = psp_arg(1);
    m->count = (int32_t)psp_arg(2);
    if (m->count > 0) m->owner = g_current ? g_current->uid : 1;
    m->uid   = g_next_uid++;
    m->used  = 1;
    psp_ret(m->uid);
}

static void hle_DeleteMutex(void) {
    psp_mutex *m = find_mutex(psp_arg(0));
    if (!m) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    m->used = 0;
    wake_waiters(W_SEMA);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

struct mutex_ctx { psp_mutex *m; uint32_t me; };
static int mutex_ready(void *p) {
    struct mutex_ctx *c = (struct mutex_ctx *)p;
    if (c->m->count == 0) return 1;
    if ((c->m->attr & PSP_MUTEX_ATTR_RECURSIVE) && c->m->owner == c->me) return 1;
    return 0;
}

static void hle_LockMutex(void) {
    /* (mutexid, lockCount, timeout_ptr) */
    psp_mutex *m = find_mutex(psp_arg(0));
    int32_t add = (int32_t)psp_arg(1);
    uint32_t tptr = psp_arg(2);
    uint32_t timeout = tptr ? psp_read32(tptr) : 0;
    if (!m) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    if (add < 1) add = 1;
    uint32_t me = g_current ? g_current->uid : 1;
    struct mutex_ctx c = { m, me };
    uint32_t rc = wait_loop(mutex_ready, &c, timeout, W_SEMA, "sceKernelLockMutex", m->name);
    if (rc == SCE_KERNEL_ERROR_OK) {
        m->owner = me;
        m->count += add;
    }
    psp_ret(rc);
}

static void hle_UnlockMutex(void) {
    /* (mutexid, unlockCount) */
    psp_mutex *m = find_mutex(psp_arg(0));
    int32_t sub = (int32_t)psp_arg(1);
    if (!m) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    if (sub < 1) sub = 1;
    m->count -= sub;
    if (m->count <= 0) {
        m->count = 0;
        m->owner = 0;
        wake_waiters(W_SEMA);
    }
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* ---- variable-size pools -------------------------------------------------
 *
 * A VPL is a memory pool a game allocates blocks out of. This one is backed by
 * the raw user-memory allocator -- the same one the thread stacks come from --
 * and the pool size is accounting rather than a reservation: the host heap is
 * one flat allocator, and carving a second one out of it would only make a
 * failure harder to see.
 *
 * LocoRoco is what put this here. It creates a pool, asks it for a block, and
 * reads the result; with `sceKernelCreateVpl` unimplemented and therefore
 * returning zero, "create failed" and "pool 0" are the same value, so the game
 * walked a list rooted at a handle that does not exist. A zero that is also a
 * valid answer is the failure mode this whole layer has to avoid. */
static psp_vpl *find_vpl(uint32_t id) {
    for (int i = 0; i < MAX_VPLS; i++)
        if (g_vpl[i].used && g_vpl[i].uid == id) return &g_vpl[i];
    return NULL;
}

static void hle_CreateVpl(void) {
    /* (name, partitionid, attr, size, option) */
    psp_vpl *v = NULL;
    for (int i = 0; i < MAX_VPLS; i++) if (!g_vpl[i].used) { v = &g_vpl[i]; break; }
    if (!v) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    memset(v, 0, sizeof *v);
    psp_str(psp_arg(0), v->name, sizeof v->name);
    v->attr      = psp_arg(2);
    v->pool_size = psp_arg(3);
    v->free_size = v->pool_size;
    v->uid  = g_next_uid++;
    v->used = 1;
    psp_ret(v->uid);
}

static void hle_DeleteVpl(void) {
    psp_vpl *v = find_vpl(psp_arg(0));
    if (!v) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    psp_sysmem_release_all_for(v->uid);
    v->used = 0;
    wake_waiters(W_VPL);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_FreeVpl(void) {
    /* (vplid, addr) */
    psp_vpl *v = find_vpl(psp_arg(0));
    if (!v) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    const uint32_t size = psp_sysmem_release_for(psp_arg(1), v->uid);
    if (size) {
        v->free_size += size;
        wake_waiters(W_VPL);
        psp_ret(SCE_KERNEL_ERROR_OK);
        return;
    }
    /* A block the pool never handed out. Saying so is better than a silent
     * success: the caller's next allocation would then be accounted wrongly. */
    psp_ret(SCE_KERNEL_ERROR_ILLEGAL_MEMBLOCK);
}

struct vpl_ctx { psp_vpl *v; uint32_t size; };
static int vpl_room(void *p) {
    struct vpl_ctx *c = (struct vpl_ctx *)p;
    return c->v->free_size >= c->size;
}

static uint32_t take_vpl_block(int blocking) {
    /* (vplid, size, void **addr, unsigned *timeout) -- the timeout is a
     * pointer, as the firmware declares it, and a null one means "wait". */
    psp_vpl *v = find_vpl(psp_arg(0));
    if (!v) return SCE_KERNEL_ERROR_UNKNOWN_UID;

    uint32_t size = psp_arg(1);
    uint32_t outp = psp_arg(2);
    uint32_t tptr = psp_arg(3);
    uint32_t timeout = tptr ? psp_read32(tptr) : 0;
    if (!size) size = 1;
    if (!outp) return SCE_KERNEL_ERROR_ILLEGAL_ADDR;

    struct vpl_ctx c = { v, size };
    if (blocking) {
        uint32_t rc = wait_loop(vpl_room, &c, timeout, W_VPL,
                                "sceKernelAllocateVpl", v->name);
        if (rc != SCE_KERNEL_ERROR_OK) {
            if (getenv("EMOTIONALSENSE_DEBUG_VPL"))
                psp_log("[VPL] AllocateVpl(uid=0x%X '%s', size=%u) failed wait: free_size=%u pool_size=%u\n",
                        v->uid, v->name, size, v->free_size, v->pool_size);
            return rc;
        }
    } else if (!vpl_room(&c)) {
        if (getenv("EMOTIONALSENSE_DEBUG_VPL"))
            psp_log("[VPL] TryAllocateVpl(uid=0x%X '%s', size=%u) NO ROOM: free_size=%u pool_size=%u sysmem_free=%u\n",
                    v->uid, v->name, size, v->free_size, v->pool_size, psp_sysmem_free());
        return SCE_KERNEL_ERROR_WAIT_TIMEOUT;   /* the try variant never blocks */
    }

    static int dbg = -1, trace;
    if (dbg < 0) { dbg = getenv("EMOTIONALSENSE_DEBUG_VPL") != NULL; trace = getenv("EMOTIONALSENSE_TRACE_VPL") != NULL; }
    uint32_t addr = psp_sysmem_alloc_for(size, v->uid);
    if (!addr) {
        if (dbg)
            psp_log("[VPL] TryAllocateVpl(uid=0x%X '%s', size=%u) SYSMEM FULL: free_size=%u pool_size=%u sysmem_free=%u\n",
                    v->uid, v->name, size, v->free_size, v->pool_size, psp_sysmem_free());
        return SCE_KERNEL_ERROR_NO_MEMORY;
    }

    v->free_size -= size;
    if (trace) psp_log("[VPL] uid=0x%X size=%u outp=%08X -> %08X\n", v->uid, size, outp, addr);
    psp_write32(outp, addr);
    return SCE_KERNEL_ERROR_OK;
}

static void hle_AllocateVpl(void)    { psp_ret(take_vpl_block(1)); }
static void hle_TryAllocateVpl(void) { psp_ret(take_vpl_block(0)); }

static void hle_ReferVplStatus(void) {
    /* (vplid, SceKernelVplInfo *) -- size, name[32], attr, poolSize, freeSize,
     * numWaitThreads. The first field is the caller's own struct size and is
     * left alone, as the kernel leaves it. */
    psp_vpl *v = find_vpl(psp_arg(0));
    if (!v) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    uint32_t info = psp_arg(1);
    if (!info) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_ADDR); return; }

    for (int i = 0; i < 32; i++) psp_write8(info + 4 + (uint32_t)i, (uint8_t)v->name[i]);
    psp_write32(info + 36, v->attr);
    psp_write32(info + 40, v->pool_size);
    psp_write32(info + 44, v->free_size);
    psp_write32(info + 48, 0);                 /* threads waiting on this pool */
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_CancelVpl(void) {
    psp_vpl *v = find_vpl(psp_arg(0));
    if (!v) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    uint32_t pnum = psp_arg(1);
    if (pnum) psp_write32(pnum, 0);
    wake_waiters(W_VPL);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* ---- callbacks -----------------------------------------------------------
 *
 * A callback is deferred work a thread has asked to run on itself: the guest
 * creates it, something notifies it, and it runs when its *own* thread next
 * reaches a point where it can be disturbed -- a wait, or an explicit
 * sceKernelCheckCallback. That ownership is the whole shape of the mechanism,
 * and it is why a callback is not an interrupt handler: an interrupt is
 * delivered to every enabled handler regardless of which thread is running,
 * while a callback waits for the thread that created it.
 *
 * It is also what stopped the game: `sceKernelCheckCallback` came back
 * unimplemented, so a load loop that checks callbacks between attempts had
 * nothing to check -- the notification was never delivered because there was no
 * delivery. LocoRoco is where this was measured: the function is reached from a
 * failed sceIoOpen, six times over. */

static psp_callback *find_callback(uint32_t id) {
    for (int i = 0; i < MAX_CBS; i++)
        if (g_cb[i].used && g_cb[i].uid == id) return &g_cb[i];
    return NULL;
}

/* Whether an id names a callback the guest has actually created. A subsystem
 * that takes a callback id (scePower's slots, and sceUmdUser's drive callback)
 * has to ask: recording an id that names nothing is how a registration becomes
 * a lie, and the lie surfaces much later, as a callback that never runs. */
int psp_callback_valid(uint32_t uid) { return find_callback(uid) != NULL; }

/* One delivery pass over the calling thread's pending callbacks. Returns how
 * many ran, which is what sceKernelCheckCallback reports as 1 or 0 -- the two
 * answers a guest uses to decide whether to keep polling.
 *
 * Guarded against re-entrance: a callback that notifies another callback (or
 * itself) must not recurse, or a game with a self-notifying callback would eat
 * the host stack instead of running. Not delivered inside a critical section
 * either -- the guest has said what it is doing cannot be disturbed, and this is
 * the same rule the interrupt path follows. */
#define CB_DELIVER_MAX 16
static int deliver_callbacks(void) {
    if (g_cb_delivering) return 0;
    if (psp_threadman_intr_disabled()) return 0;

    uint32_t me = g_tls_me ? g_tls_me->uid : 0;
    int ran = 0;
    g_cb_delivering = 1;

    for (int i = 0; i < MAX_CBS && ran < CB_DELIVER_MAX; i++) {
        psp_callback *c = &g_cb[i];
        if (!c->used || !c->notify_count || c->owner != me) continue;

        /* The function pointer is a guest address: a callback the discovery
         * never found cannot be called, and saying so is the difference between
         * a missing function and a delivery that silently did nothing. */
        if (!psp_lookup(c->func)) {
            g_cb_unresolved++;
            if (g_cb_unresolved_logged < 4) {
                g_cb_unresolved_logged++;
                psp_log(
                        "psprecomp: callback '%s' (uid %u) points at 0x%08X, which is not a"
                        " recompiled function -- notification dropped\n",
                        c->name, c->uid, c->func);
            }
            c->notify_count = 0;
            continue;
        }

        uint32_t arg = c->notify_arg;
        c->notify_count--;
        c->notify_arg = 0;

        /* A real callback does not disturb what it interrupted, so the whole
         * register file is saved and restored around it -- the same contract as
         * an interrupt handler, and the same one a thread body gets on entry. */
        psp_cpu_state saved = psp_cpu;        psp_cpu.r[PSP_REG_A0] = c->arg;      /* what the guest passed at create time */
        psp_cpu.r[PSP_REG_A1] = arg;         /* and what the notification carried */
        psp_cpu.r[PSP_REG_A2] = c->arg;      /* the PSP's signature is (count, arg, common): games read common here */
        psp_cpu.r[PSP_REG_RA] = 0;
        if (getenv("EMOTIONALSENSE_TRACE_CB"))
            psp_log("cbr: uid=%u func=%08X arg=%08X\n", c->uid, c->func, arg);
        psp_call_from_host(c->func);
        c->delivery_status = (int32_t)psp_cpu.r[PSP_REG_V0];
        psp_cpu = saved;

        g_cb_deliveries++;
        ran++;
    }

    /* Anything left over is a notification we could not deliver in one pass:
     * counted, so a callback that keeps re-arming itself is visible rather than
     * silently dropped. */
    if (ran == CB_DELIVER_MAX) g_cb_deliver_deferred++;

    g_cb_delivering = 0;
    return ran;
}

/* Called at every point where the guest waits, next to the interrupt delivery:
 * "time passes, another thread runs, deferred work may run" is one thing, and
 * the five wait points must not drift apart on it. */
static void deliver_tick(void) {
    check_terminated();
    psp_intr_tick();
    deliver_callbacks();
}

static void hle_CreateCallback(void) {
    psp_callback *c = NULL;
    for (int i = 0; i < MAX_CBS; i++) if (!g_cb[i].used) { c = &g_cb[i]; break; }
    if (!c) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    memset(c, 0, sizeof *c);
    psp_str(psp_arg(0), c->name, sizeof c->name);
    c->func  = psp_arg(1);
    c->arg   = psp_arg(2);
    c->owner = g_tls_me ? g_tls_me->uid : 0;
    c->uid   = g_next_uid++;
    c->used  = 1;
    psp_ret(c->uid);
}

static void hle_DeleteCallback(void) {
    psp_callback *c = find_callback(psp_arg(0));
    if (!c) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    c->used = 0;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_NotifyCallback(void) {
    /* (cbid, arg2). Queues work on the callback's own thread; it does not run
     * here, because "here" may be another thread entirely. */
    psp_callback *c = find_callback(psp_arg(0));
    if (!c) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    c->notify_arg = psp_arg(1);
    if (c->notify_count < 0x7FFFFFFF) c->notify_count++;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* Queue a notification from another subsystem (sceUmdUser's drive callback).
 * Same contract as sceKernelNotifyCallback, but callable from C. */
int psp_callback_notify(uint32_t uid, uint32_t arg) {
    psp_callback *c = find_callback(uid);
    if (getenv("EMOTIONALSENSE_TRACE_CB"))
        psp_log("cbn: uid=%u arg=%08X found=%d owner=%u me=%u\n", uid, arg,
                c != NULL, c ? c->owner : 0, g_tls_me ? g_tls_me->uid : 0);
    if (!c) return 0;
    c->notify_arg = arg;
    if (c->notify_count < 0x7FFFFFFF) c->notify_count++;
    return 1;
}

static void hle_CancelCallback(void) {
    psp_callback *c = find_callback(psp_arg(0));
    if (!c) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    c->notify_count = 0;
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_CheckCallback(void) {
    /* The explicit check point, and the one a game uses to decide whether to
     * keep polling: 1 if a callback ran, 0 if none was pending. */
    psp_ret(deliver_callbacks() ? 1u : 0u);
}

uint64_t psp_threadman_callback_deliveries(void) { return g_cb_deliveries; }
uint64_t psp_threadman_callback_unresolved(void) { return g_cb_unresolved; }
uint64_t psp_threadman_callback_deferred(void) { return g_cb_deliver_deferred; }

uint64_t psp_threadman_created(void) { return g_created; }
uint64_t psp_threadman_started(void) { return g_started; }

void psp_threadman_register(void) {
    /* NIDs are SHA-1(name)[0:4] little-endian; tests/test_hle.c verifies every
     * pair below. */
    psp_hle_register(0x446D8DE6, "ThreadManForUser", "sceKernelCreateThread",            hle_CreateThread);
    psp_hle_register(0xF475845D, "ThreadManForUser", "sceKernelStartThread",             hle_StartThread);
    psp_hle_register(0xAA73C935, "ThreadManForUser", "sceKernelExitThread",              hle_ExitThread);
    psp_hle_register(0x809CE29B, "ThreadManForUser", "sceKernelExitDeleteThread",        hle_ExitDeleteThread);
    psp_hle_register(0x616403BA, "ThreadManForUser", "sceKernelTerminateThread",         hle_TerminateThread);
    psp_hle_register(0x9FA03CD3, "ThreadManForUser", "sceKernelDeleteThread",            hle_DeleteThread);
    psp_hle_register(0xCEADEB47, "ThreadManForUser", "sceKernelDelayThread",             hle_DelayThread);
    psp_hle_register(0x68DA9E36, "ThreadManForUser", "sceKernelDelayThreadCB",           hle_DelayThread);
    psp_hle_register(0x9ACE131E, "ThreadManForUser", "sceKernelSleepThread",             hle_SleepThread);
    psp_hle_register(0x82826F70, "ThreadManForUser", "sceKernelSleepThreadCB",           hle_SleepThread);
    psp_hle_register(0xD59EAD2F, "ThreadManForUser", "sceKernelWakeupThread",            hle_WakeupThread);
    psp_hle_register(0xFCCFAD26, "ThreadManForUser", "sceKernelCancelWakeupThread",      hle_CancelWakeupThread);
    psp_hle_register(0x278C0DF5, "ThreadManForUser", "sceKernelWaitThreadEnd",           hle_WaitThreadEnd);
    psp_hle_register(0x840E8133, "ThreadManForUser", "sceKernelWaitThreadEndCB",         hle_WaitThreadEnd);
    psp_hle_register(0x3B183E26, "ThreadManForUser", "sceKernelGetThreadExitStatus",     hle_GetThreadExitStatus);
    psp_hle_register(0x293B45B8, "ThreadManForUser", "sceKernelGetThreadId",             hle_GetThreadId);
    psp_hle_register(0x9944F31F, "ThreadManForUser", "sceKernelSuspendThread",           hle_SuspendThread);
    psp_hle_register(0x75156E8F, "ThreadManForUser", "sceKernelResumeThread",            hle_ResumeThread);
    psp_hle_register(0x71BC9871, "ThreadManForUser", "sceKernelChangeThreadPriority",    hle_ChangeThreadPriority);
    psp_hle_register(0x94AA61EE, "ThreadManForUser", "sceKernelGetThreadCurrentPriority",hle_GetThreadCurrentPriority);
    psp_hle_register(0xEA748E31, "ThreadManForUser", "sceKernelChangeCurrentThreadAttr", hle_ChangeCurrentThreadAttr);
    psp_hle_register(0x52089CA1, "ThreadManForUser", "sceKernelGetThreadStackFreeSize",  hle_GetThreadStackFreeSize);

    psp_hle_register(0xDB738F35, "ThreadManForUser", "sceKernelGetSystemTime",           hle_GetSystemTime);
    psp_hle_register(0x82BC5777, "ThreadManForUser", "sceKernelGetSystemTimeWide",       hle_GetSystemTimeWide);
    psp_hle_register(0x369ED59D, "ThreadManForUser", "sceKernelGetSystemTimeLow",        hle_GetSystemTimeLow);

    psp_hle_register(0xD6DA4BA1, "ThreadManForUser", "sceKernelCreateSema",              hle_CreateSema);
    psp_hle_register(0x28B6489C, "ThreadManForUser", "sceKernelDeleteSema",              hle_DeleteSema);
    psp_hle_register(0x3F53E640, "ThreadManForUser", "sceKernelSignalSema",              hle_SignalSema);
    psp_hle_register(0x4E3A1105, "ThreadManForUser", "sceKernelWaitSema",                hle_WaitSema);
    psp_hle_register(0x6D212BAC, "ThreadManForUser", "sceKernelWaitSemaCB",              hle_WaitSema);
    psp_hle_register(0x58B1F937, "ThreadManForUser", "sceKernelPollSema",                hle_PollSema);
    psp_hle_register(0x8FFDF9A2, "ThreadManForUser", "sceKernelCancelSema",              hle_CancelSema);

    psp_hle_register(0x55C20A00, "ThreadManForUser", "sceKernelCreateEventFlag",         hle_CreateEventFlag);
    psp_hle_register(0xEF9E4C70, "ThreadManForUser", "sceKernelDeleteEventFlag",         hle_DeleteEventFlag);
    psp_hle_register(0x1FB15A32, "ThreadManForUser", "sceKernelSetEventFlag",            hle_SetEventFlag);
    psp_hle_register(0x812346E4, "ThreadManForUser", "sceKernelClearEventFlag",          hle_ClearEventFlag);
    psp_hle_register(0x402FCF22, "ThreadManForUser", "sceKernelWaitEventFlag",           hle_WaitEventFlag);
    psp_hle_register(0x328C546A, "ThreadManForUser", "sceKernelWaitEventFlagCB",         hle_WaitEventFlag);
    psp_hle_register(0x30FD48F0, "ThreadManForUser", "sceKernelPollEventFlag",           hle_PollEventFlag);
    psp_hle_register(0xA66B0120, "ThreadManForUser", "sceKernelReferEventFlagStatus",    hle_ReferEventFlagStatus);

    psp_hle_register(0xB7D098C6, "ThreadManForUser", "sceKernelCreateMutex",             hle_CreateMutex);
    psp_hle_register(0xF8170FBE, "ThreadManForUser", "sceKernelDeleteMutex",             hle_DeleteMutex);
    psp_hle_register(0xB011B11F, "ThreadManForUser", "sceKernelLockMutex",               hle_LockMutex);
    psp_hle_register(0x6B30100F, "ThreadManForUser", "sceKernelUnlockMutex",             hle_UnlockMutex);

    psp_hle_register(0x56C039B5, "ThreadManForUser", "sceKernelCreateVpl",               hle_CreateVpl);
    psp_hle_register(0x89B3D48C, "ThreadManForUser", "sceKernelDeleteVpl",               hle_DeleteVpl);
    psp_hle_register(0xBED27435, "ThreadManForUser", "sceKernelAllocateVpl",             hle_AllocateVpl);
    psp_hle_register(0xEC0A693F, "ThreadManForUser", "sceKernelAllocateVplCB",           hle_AllocateVpl);
    psp_hle_register(0xAF36D708, "ThreadManForUser", "sceKernelTryAllocateVpl",          hle_TryAllocateVpl);
    psp_hle_register(0xB736E9FF, "ThreadManForUser", "sceKernelFreeVpl",                 hle_FreeVpl);
    psp_hle_register(0x39810265, "ThreadManForUser", "sceKernelReferVplStatus",          hle_ReferVplStatus);
    psp_hle_register(0x1D371B8A, "ThreadManForUser", "sceKernelCancelVpl",               hle_CancelVpl);

    psp_hle_register(0xE81CAF8F, "ThreadManForUser", "sceKernelCreateCallback",          hle_CreateCallback);
    psp_hle_register(0xEDBA5844, "ThreadManForUser", "sceKernelDeleteCallback",          hle_DeleteCallback);
    psp_hle_register(0xC11BA8C4, "ThreadManForUser", "sceKernelNotifyCallback",          hle_NotifyCallback);
    psp_hle_register(0xBA4051D6, "ThreadManForUser", "sceKernelCancelCallback",          hle_CancelCallback);
    psp_hle_register(0x349D6D6C, "ThreadManForUser", "sceKernelCheckCallback",           hle_CheckCallback);
}
