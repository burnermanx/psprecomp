/* psprecomp — HLE dispatch. See include/psprecomp/hle.h. */

#include "psprecomp/hle.h"
#include "psprecomp/log.h"
#include "psprecomp/dispatch.h"
#include "psprecomp/perf.h"
#include "psprecomp/window.h"
#include "psprecomp/render.h"
#include "psprecomp/mem.h"
#include "psprecomp/audio_hist.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "host_clock.h"

#define HLE_MAX 512

/* Host microseconds on the trace line. The vblank alone is 16.7 ms, too
 * coarse to measure a 5.8 ms keysound block; audio_rate.py uses this stamp
 * to compare each block with the ideal grid. */
static uint64_t trace_now_us(void) {
    return host_clock_us();
}

static psp_hle_entry g_entry[HLE_MAX];
static psp_hle_fn    g_fn[HLE_MAX];
static int           g_count;
static uint64_t      g_calls[HLE_MAX];      /* per registered entry */

/* Performance log: the firmware call the running host thread is inside, so a
 * park (a CPU handover) can be charged to it. Slot HLE_MAX is "no call". */
static __thread int  g_perf_cur = HLE_MAX;
static __thread uint64_t g_perf_cur_since;   /* when the thread entered g_perf_cur (perf log on) */
/* Perf log, per host thread: the longest firmware call since it last took the CPU, among the calls that
 * kept the CPU throughout (a call that parked is a wait, not work). g_perf_take counts the takes. */
static __thread uint64_t g_perf_take, g_perf_long_us;
static __thread int      g_perf_long = HLE_MAX;
static uint64_t      g_perf_sw[HLE_MAX + 1], g_perf_to[HLE_MAX + 1];
static uint64_t      g_perf_snap[HLE_MAX + 1], g_perf_snap_to[HLE_MAX + 1];

void psp_hle_perf_note(int kind) {
    uint64_t *a = kind ? g_perf_to : g_perf_sw;
    __atomic_fetch_add(&a[g_perf_cur], 1, __ATOMIC_RELAXED);
}

/* The firmware call this host thread is inside ("-" for none) and, through *us, how long it has been in it
 * (perf log on). For the perf log's long-hold lines. */
const char *psp_hle_perf_cur(uint64_t *us) {
    if (g_perf_cur == HLE_MAX) { *us = 0; return "-"; }
    *us = g_perf_cur_since ? host_clock_us() - g_perf_cur_since : 0;
    return g_entry[g_perf_cur].name ? g_entry[g_perf_cur].name : "?";
}

/* The calling thread has just taken the CPU: start its longest-call record again. */
void psp_hle_perf_took_cpu(void) {
    g_perf_take++;
    g_perf_long_us = 0;
    g_perf_long = HLE_MAX;
}

/* The longest firmware call since this thread took the CPU ("-" for none), its length in *us. */
const char *psp_hle_perf_longest(uint64_t *us) {
    *us = g_perf_long_us;
    if (g_perf_long == HLE_MAX) return "-";
    return g_entry[g_perf_long].name ? g_entry[g_perf_long].name : "?";
}

/* "name=switches/timeouts ..." for the n calls with most switches (since the last
 * delta call when `delta`). */
void psp_hle_perf_top(char *out, size_t cap, int delta, int n) {
    uint64_t sw[HLE_MAX + 1], to[HLE_MAX + 1];
    for (int i = 0; i <= HLE_MAX; i++) {
        uint64_t s = __atomic_load_n(&g_perf_sw[i], __ATOMIC_RELAXED);
        uint64_t t = __atomic_load_n(&g_perf_to[i], __ATOMIC_RELAXED);
        sw[i] = delta ? s - g_perf_snap[i] : s;
        to[i] = delta ? t - g_perf_snap_to[i] : t;
        if (delta) { g_perf_snap[i] = s; g_perf_snap_to[i] = t; }
    }
    size_t k = 0;
    out[0] = 0;
    for (int r = 0; r < n; r++) {
        int best = -1;
        for (int i = 0; i <= HLE_MAX; i++) if (sw[i] && (best < 0 || sw[i] > sw[best])) best = i;
        if (best < 0) break;
        const char *nm = best == HLE_MAX ? "(outside a call)" : g_entry[best].name ? g_entry[best].name : "?";
        int w = snprintf(out + k, cap - k, "%s%s=%llu/%llu", r ? " " : "", nm, (unsigned long long)sw[best], (unsigned long long)to[best]);
        if (w < 0 || (size_t)w >= cap - k) break;
        k += (size_t)w;
        sw[best] = 0;
    }
}

/* Unimplemented NIDs, counted individually: "9 so far" says nothing about
 * whether one call is being made a billion times. */
#define UNIMPL_DISTINCT 64
static struct { uint32_t nid; uint64_t n; } g_unimpl[UNIMPL_DISTINCT];
static int g_unimpl_n;

void psp_hle_register(uint32_t nid, const char *lib, const char *name, psp_hle_fn fn) {
    /* Re-registering replaces, so a game repo can override one function
     * without forking the table. */
    for (int i = 0; i < g_count; i++) {
        if (g_entry[i].nid == nid) { g_fn[i] = fn; g_entry[i].name = name; return; }
    }
    if (g_count >= HLE_MAX) return;
    g_entry[g_count].nid = nid;
    g_entry[g_count].lib = lib;
    g_entry[g_count].name = name;
    g_fn[g_count] = fn;
    g_count++;
}

/* Register a NID whose name is genuinely unknown.
 *
 * Every named entry is verified against SHA-1 of its own name, which is what
 * makes the table self-checking -- and which correctly refuses a made-up name.
 * But a firmware entry point can be *observed* without being *identified*: the
 * game calls it, the NID is exact, and no plausible name hashes to it.
 *
 * The wrong response is to invent a name so the entry can be registered. That
 * produces a table which runs, looks right, and lies about what it implements.
 * The right response is to make "unidentified" representable: registered and
 * callable, marked as unnamed, and skipped by the NID check by construction
 * rather than by exception. */
void psp_hle_register_unnamed(uint32_t nid, const char *lib, psp_hle_fn fn) {
    psp_hle_register(nid, lib, NULL, fn);
}

int psp_hle_is_named(int index) {
    return index >= 0 && index < g_count && g_entry[index].name != NULL;
}

const char *psp_hle_name(uint32_t nid) {
    for (int i = 0; i < g_count; i++)
        if (g_entry[i].nid == nid) return g_entry[i].name;
    return NULL;
}

psp_hle_fn psp_hle_get(uint32_t nid) {
    for (int i = 0; i < g_count; i++)
        if (g_entry[i].nid == nid) return g_fn[i];
    return NULL;
}

int psp_hle_count(void) { return g_count; }

const psp_hle_entry *psp_hle_entries(int *count) {
    if (count) *count = g_count;
    return g_entry;
}

/* Calls made so far to the entries whose name starts with `prefix` (NULL = all). A test aid: the vblank trace
 * (EMOTIONALSENSE_TRACE_VBDT) differences it from frame to frame. */
uint64_t psp_hle_calls_named(const char *prefix) {
    uint64_t n = 0;
    for (int i = 0; i < g_count; i++)
        if (!prefix || (g_entry[i].name && !strncmp(g_entry[i].name, prefix, strlen(prefix)))) n += g_calls[i];
    return n;
}

/* The firmware calls made since the previous call of this function, busiest first (at most 8 names), as one
 * log line; nothing is printed when fewer than `min_total` calls were made. */
void psp_hle_delta_report(const char *tag, uint64_t min_total) {
    static uint64_t snap[HLE_MAX];
    uint64_t total = 0, d[HLE_MAX];
    for (int i = 0; i < g_count; i++) { d[i] = g_calls[i] - snap[i]; snap[i] = g_calls[i]; total += d[i]; }
    if (total < min_total) return;
    psp_log("%s calls:", tag);
    for (int k = 0; k < 8; k++) {
        int best = -1;
        for (int i = 0; i < g_count; i++) if (d[i] && (best < 0 || d[i] > d[best])) best = i;
        if (best < 0) break;
        psp_log(" %s=%llu", g_entry[best].name ? g_entry[best].name : "?", (unsigned long long)d[best]);
        d[best] = 0;
    }
    psp_log("\n");
}

/* A short history of firmware calls that returned zero.
 *
 * Zero is the value a game most often treats as an address, so a stubbed or
 * failing call returning it tends to surface far away as a wild pointer --
 * typically a table walk starting near address 0. When that happens the useful
 * question is "which call handed the game a null?", and by then the call is
 * long gone. Keeping the last few makes the answer immediate instead of
 * requiring a second run with different instrumentation. */
#define ZERO_HISTORY 16
static struct { uint32_t nid; const char *name; } g_zero[ZERO_HISTORY];
/* Every zero-returning call, not just the last few. A game that spins on a
 * stubbed call reaches billions of these, so this has to be wider than int:
 * an `int` here wraps, and the wrap then travels into the dump, which prints a
 * negative count and indexes the ring with a negative offset. Measured on
 * LocoRoco: `last -1396532617 firmware calls`. */
static uint64_t g_zero_n;

static void note_zero(uint32_t nid, const char *name) {
    g_zero[g_zero_n % ZERO_HISTORY].nid = nid;
    g_zero[g_zero_n % ZERO_HISTORY].name = name;
    g_zero_n++;
}

void psp_hle_dump_recent(FILE *out) {
    if (!g_zero_n) {
        fprintf(out, "  (no firmware call returned zero)\n");
        return;
    }
    unsigned n = (unsigned)(g_zero_n < ZERO_HISTORY ? g_zero_n : ZERO_HISTORY);
    /* Read this list with care: SCE_KERNEL_ERROR_OK is also zero, so a
     * successful call that returns nothing appears here exactly like a
     * handle-returning call that failed. The entries worth suspecting are the
     * ones whose name implies an address or an id -- GetBlockHeadAddr,
     * GetModuleId, the Create/Alloc family. The rest are noise.
     *
     * That ambiguity is a limitation of this instrument, not of the runtime:
     * distinguishing the two needs per-function knowledge of what the return
     * value means, which the table does not currently carry. */
    fprintf(out, "  last %u firmware calls that returned zero (%llu in total),"
                 " newest first\n"
                 "  (note: success is also zero -- see the comment in hle.c):\n",
            n, (unsigned long long)g_zero_n);
    for (unsigned i = 1; i <= n; i++) {
        unsigned k = (unsigned)((g_zero_n - i) % ZERO_HISTORY);
        fprintf(out, "    0x%08X  %s\n", g_zero[k].nid,
                g_zero[k].name ? g_zero[k].name : "(unimplemented)");
    }
}

/* How many unimplemented calls to name before falling silent.
 *
 * The message used to print once per call, which is fine for a game that makes
 * a handful and ruinous for one that spins: a single 30-second run of LocoRoco
 * waiting on one stubbed call wrote 26 926 971 lines -- 1.37 GB of log, for one
 * call worth naming. Bring-up produces that shape constantly, so the ceiling is
 * not cosmetic, and neither is the total: it is what keeps a silenced message
 * distinguishable from a message that stopped happening. */
#define UNIMPL_LOGGED 8
static uint64_t g_unimpl_total;
static uint64_t g_unimpl_logged;

/* Optional observer of every firmware call (the host's crash report keeps a ring of them). */
void (*psp_hle_trace_hook)(uint32_t nid, const char *name);

void psp_hle_call(uint32_t nid) {
    static int trace_uid = -2;
    if (trace_uid == -2) {
        const char *e = getenv("EMOTIONALSENSE_TRACE_HLE_THREAD");
        /* "all" exists because the game creates a fresh sound thread per
         * scene: a uid learned from one run is wrong in the next. */
        if (e && !strcmp(e, "all")) trace_uid = -1;
        else trace_uid = e ? atoi(e) : -3;
    }
    if (nid == 0x237DBD4Fu)
        psp_log("psp_hle_call ENTERED for 0x237DBD4F (%d entries registered)\n", g_count);
    for (int i = 0; i < g_count; i++) {
        if (g_entry[i].nid == nid) {
            g_calls[i]++;
            if (psp_hle_trace_hook) psp_hle_trace_hook(nid, g_entry[i].name);
            if (trace_uid == -1 || (trace_uid >= 0 && (int)psp_threadman_current_uid() == trace_uid))
                psp_log("hle[%u@%llu]: %s(0x%08X,0x%08X,0x%08X,0x%08X) ra=0x%08X t=%llu\n",
                        psp_threadman_current_uid(), (unsigned long long)psp_display_vblanks(), g_entry[i].name,
                        psp_cpu.r[PSP_REG_A0], psp_cpu.r[PSP_REG_A1],
                        psp_cpu.r[PSP_REG_A2], psp_cpu.r[PSP_REG_A3],
                        psp_cpu.r[PSP_REG_RA], (unsigned long long)trace_now_us());
            int perf_prev = g_perf_cur;
            uint64_t perf_prev_since = g_perf_cur_since;
            const uint64_t take0 = g_perf_take;
            g_perf_cur = i;
            if (psp_perf_on) g_perf_cur_since = host_clock_us();
            g_fn[i]();
            if (psp_perf_on && g_perf_take == take0 && g_perf_cur_since) {
                const uint64_t d = host_clock_us() - g_perf_cur_since;
                if (d > g_perf_long_us) { g_perf_long_us = d; g_perf_long = i; }
            }
            g_perf_cur = perf_prev;
            g_perf_cur_since = perf_prev_since;
            if (psp_cpu.r[PSP_REG_V0] == 0) note_zero(nid, g_entry[i].name);
            return;
        }
    }
    note_zero(nid, NULL);
    if (psp_hle_trace_hook) psp_hle_trace_hook(nid, NULL);

    /* Unimplemented. Naming the function is the whole point — bringing a game
     * up is largely the process of watching this message stop appearing, and
     * "0x237DBD4F" is far less use than "sceKernelAllocPartitionMemory".
     *
     * Returning 0 rather than aborting is deliberate: many firmware calls are
     * advisory (version reporting, profiling hooks) and a game will run past
     * them happily. One that genuinely needed the result will fail visibly
     * soon after, with this line already in the log. */
    g_unimpl_total++;
    {
        int k = 0;
        while (k < g_unimpl_n && g_unimpl[k].nid != nid) k++;
        if (k == g_unimpl_n && g_unimpl_n < UNIMPL_DISTINCT) g_unimpl[g_unimpl_n++].nid = nid;
        if (k < g_unimpl_n) g_unimpl[k].n++;
    }
    if (g_unimpl_logged < UNIMPL_LOGGED) {
        g_unimpl_logged++;
        psp_log("psprecomp: unimplemented firmware call 0x%08X\n", nid);
    } else if (g_unimpl_logged == UNIMPL_LOGGED) {
        /* Say so, once. A message that stopped appearing because it was silenced
         * must not read as a message that stopped happening: "bringing a game up
         * is largely the process of watching those messages stop appearing" is
         * how progress is measured here, so the instrument has to keep the two
         * apart. The total below the message is what makes them apart. */
        g_unimpl_logged++;
        psp_log(
                "psprecomp: further unimplemented firmware calls are counted, not"
                " printed -- %llu so far, see psp_hle_unimplemented_calls()\n",
                (unsigned long long)g_unimpl_total);
    }
    psp_ret(0);
}

/* Total unimplemented calls, including the ones past the ceiling above: the
 * number that says whether a silenced message is one call or a billion. */
uint64_t psp_hle_unimplemented_calls(void)  { return g_unimpl_total; }
uint64_t psp_hle_unimplemented_logged(void) { return g_unimpl_logged; }

void psp_hle_unimplemented_reset(void) {
    g_unimpl_total = 0;
    g_unimpl_logged = 0;
}

uint64_t psp_hle_zero_calls(void) { return g_zero_n; }

/* Every firmware function called, busiest first. A game that is slow rather
 * than stuck shows here what it is spending its calls on. */
void psp_hle_dump_counts(FILE *out, int limit) {
    typedef struct { uint64_t n; uint32_t nid; const char *name; } count_row;
    count_row row[HLE_MAX + UNIMPL_DISTINCT];
    int rows = 0;
    for (int i = 0; i < g_count; i++)
        if (g_calls[i]) { row[rows].n = g_calls[i]; row[rows].nid = g_entry[i].nid; row[rows].name = g_entry[i].name; rows++; }
    for (int k = 0; k < g_unimpl_n; k++) { row[rows].n = g_unimpl[k].n; row[rows].nid = g_unimpl[k].nid; row[rows].name = NULL; rows++; }
    for (int i = 1; i < rows; i++)          /* insertion sort: tens of rows */
        for (int j = i; j > 0 && row[j].n > row[j - 1].n; j--) {
            count_row t = row[j]; row[j] = row[j - 1]; row[j - 1] = t;
        }
    fprintf(out, "firmware calls, busiest first:\n");
    for (int i = 0; i < rows && i < limit; i++)
        fprintf(out, "  %12llu  0x%08X  %s\n", (unsigned long long)row[i].n, row[i].nid,
                row[i].name ? row[i].name : "(unimplemented)");
}

const char *psp_str(uint32_t addr, char *dst, size_t cap) {
    size_t n = 0;
    if (cap == 0) return dst;
    while (n + 1 < cap) {
        uint8_t c = psp_read8(addr + (uint32_t)n);
        if (!c) break;
        dst[n++] = (char)c;
    }
    dst[n] = '\0';
    return dst;
}

static void miss_context(void) { psp_trace_dump(); psp_hle_dump_recent(psp_log_stream()); }

void psp_hle_init(void) {
    psp_set_miss_context(miss_context);
    psprecomp_audio_reset();
    psp_sysmem_init();
    psp_sysmem_register();
    psp_threadman_init();
    psp_threadman_register();
    psp_intrman_init();
    psp_intrman_register();
    psp_display_init();
    psp_display_register();
    psp_ge_init();
    psp_ge_register();
    psp_sas_init();
    psp_sas_register();
    psp_io_init();
    psp_io_register();
    psp_misc_init();
    psp_misc_register();
    psp_power_init();
    psp_power_register();
}

/* Round 36 (a game loaded as a library by a shell): ends every thread the runtime started, gives the window back, frees the GPU, the audio
 * output and the guest memory. Call from the thread that runs the host loop, once; nothing of the runtime may be called afterwards, and
 * the library can be unloaded. Returns the number of guest threads that would not end (0 is clean). */
int psp_runtime_shutdown(void) {
    const int stuck = psp_threadman_shutdown();
    if (stuck) return stuck;   /* never free the runtime under live guest threads */
    psp_ge_shutdown();
    psp_io_reset();
    psp_window_stop();
    psp_render_current()->shutdown();
    psprecomp_audio_shutdown();
    psp_mem_free();
    psp_display_free();
    psp_dispatch_free();
    psp_log_close();
    return stuck;
}
