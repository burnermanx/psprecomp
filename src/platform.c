/* psprecomp -- platform hints for the threads that run the guest.
 *
 * Nothing here changes what the guest computes; it changes how the host
 * schedules the threads that compute it. On a PC every function is a no-op
 * unless asked (EMOTIONALSENSE_PIN). On Android:
 *   - guest threads get a better nice value (setpriority), the most an app may
 *     do without a permission, and a 1 ns timer slack (default 50 us), so a
 *     100 us guest delay is not stretched by the kernel;
 *   - a Performance Hint session (ADPF, API 33+) is opened for the main guest
 *     thread with a 16.68 ms target and told how long each frame really took,
 *     so the governor can raise the clock before the frame is late. Looked up
 *     with dlsym: below API 33 the lookup fails and nothing happens.
 * Each decision is logged (performance log / logcat) with what the system
 * accepted, because on a phone nobody can attach a debugger to find out. */
#define _GNU_SOURCE 1
#include "psprecomp/perf.h"
#include "psprecomp/log.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) || defined(__ANDROID__)
#  include <sched.h>
#  include <unistd.h>
#  include <sys/resource.h>
#  include <sys/syscall.h>
#  include <sys/prctl.h>
#  include <dlfcn.h>
#endif

#if defined(__linux__) || defined(__ANDROID__)
static int my_tid(void) { return (int)syscall(SYS_gettid); }

/* EMOTIONALSENSE_PIN=<cpu>[,<cpu>...] | big : keep every guest thread on these cores.
 * The guest is one logical CPU (the baton), so one core is enough, and a
 * hand-over between threads on the same core is a cheap local wakeup instead
 * of a cross-cluster one. "big" picks the cores with the highest max frequency
 * when sysfs can be read. Off by default: on a phone it has to be measured. */
static int parse_pin(cpu_set_t *set) {
    const char *e = getenv("EMOTIONALSENSE_PIN");
    if (!e || !*e || !strcmp(e, "0")) return 0;
    CPU_ZERO(set);
    if (!strcmp(e, "big")) {
        long n = sysconf(_SC_NPROCESSORS_CONF);
        long best = 0, f[64];
        if (n > 64) n = 64;
        for (long i = 0; i < n; i++) {
            char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", i);
            FILE *fp = fopen(p, "r");
            f[i] = 0;
            if (fp) { if (fscanf(fp, "%ld", &f[i]) != 1) f[i] = 0; fclose(fp); }
            if (f[i] > best) best = f[i];
        }
        if (!best) return -1;                 /* sysfs unreadable: say so, pin nothing */
        /* The top cluster. When it is a single "prime" core, use it together with the next tier so
         * the system keeps a core for its own work. */
        long second = 0;
        for (long i = 0; i < n; i++) if (f[i] < best && f[i] > second) second = f[i];
        long top = 0;
        for (long i = 0; i < n; i++) if (f[i] == best) top++;
        for (long i = 0; i < n; i++) if (f[i] == best || (top == 1 && f[i] == second)) CPU_SET((int)i, set);
        return 1;
    }
    for (const char *p = e; *p;) {
        char *end;
        long c = strtol(p, &end, 10);
        if (end == p) break;
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET((int)c, set);
        p = *end == ',' ? end + 1 : end;
    }
    return CPU_COUNT(set) ? 1 : -1;
}
#endif

void psp_platform_boost_thread(const char *role) {
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t set;
    int pin = parse_pin(&set);
    if (pin > 0) {
        int rc = sched_setaffinity(0, sizeof set, &set);
        char cpus[128]; size_t k = 0; cpus[0] = 0;
        for (int i = 0; i < CPU_SETSIZE && k + 6 < sizeof cpus; i++)
            if (CPU_ISSET(i, &set)) k += (size_t)snprintf(cpus + k, sizeof cpus - k, "%s%d", k ? "," : "", i);
        psp_perf_note("platform: %s tid %d pinned to cpu %s -> %s\n", role, my_tid(), cpus, rc ? "refused" : "ok");
    } else if (pin < 0) {
        static int said;
        if (!said) { said = 1; psp_perf_note("platform: EMOTIONALSENSE_PIN could not be applied (no frequency info or bad list)\n"); }
    }
#endif
#ifdef __ANDROID__
    int before = getpriority(PRIO_PROCESS, 0);
    int rc = setpriority(PRIO_PROCESS, 0, -4);   /* THREAD_PRIORITY_DISPLAY */
    int after = getpriority(PRIO_PROCESS, 0);
    int slack_rc = prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    int slack = (int)prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
    psp_perf_note("platform: %s tid %d nice %d -> %d (setpriority %s), timer slack %d ns (%s)\n", role, my_tid(),
                  before, after, rc ? "refused" : "ok", slack, slack_rc ? "refused" : "ok");
#else
    (void)role;
#endif
}

/* ---- ADPF -------------------------------------------------------------- */
#ifdef __ANDROID__
typedef void *(*fn_get_manager)(void);
typedef void *(*fn_create_session)(void *mgr, const int32_t *tids, size_t n, int64_t target_ns);
typedef int   (*fn_report)(void *session, int64_t actual_ns);
static void *g_session;
static fn_report g_report;
static int g_adpf_tried;
static int g_adpf_owner;        /* tid of the thread whose frames are reported */
static uint64_t g_adpf_reports;
static uint64_t g_adpf_fail;
#endif

void psp_platform_frame_work(uint64_t work_ns) {
#ifdef __ANDROID__
    if (g_adpf_tried && my_tid() != g_adpf_owner) return;
    if (!g_adpf_tried) {
        g_adpf_tried = 1;
        g_adpf_owner = my_tid();
        void *h = dlopen("libandroid.so", RTLD_NOW);
        fn_get_manager gm = h ? (fn_get_manager)dlsym(h, "APerformanceHint_getManager") : NULL;
        fn_create_session cs = h ? (fn_create_session)dlsym(h, "APerformanceHint_createSession") : NULL;
        g_report = h ? (fn_report)dlsym(h, "APerformanceHint_reportActualWorkDuration") : NULL;
        if (!gm || !cs || !g_report) {
            psp_perf_note("platform: ADPF not available (API below 33)\n");
        } else {
            void *mgr = gm();
            int32_t tid = my_tid();
            if (mgr) g_session = cs(mgr, &tid, 1, 16683000);
            psp_perf_note("platform: ADPF %s (manager %s) for tid %d, target 16.68 ms\n",
                          g_session ? "session open" : "session refused", mgr ? "ok" : "none", tid);
        }
    }
    if (g_session && g_report) {
        int rc = g_report(g_session, (int64_t)work_ns);
        g_adpf_reports++;
        if (rc) g_adpf_fail++;
        if (g_adpf_reports == 600) psp_perf_note("platform: ADPF 600 reports, %llu refused\n", (unsigned long long)g_adpf_fail);
    }
#else
    (void)work_ns;
#endif
}
