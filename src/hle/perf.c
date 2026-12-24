/* psprecomp -- performance log. See include/psprecomp/perf.h. */
#include "psprecomp/perf.h"
#include "psprecomp/hle.h"
#include "psprecomp/render.h"
#include "psprecomp/audio_hist.h"
#include "psprecomp/log.h"
#include "host_clock.h"
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __ANDROID__
#  include <android/log.h>
#endif
#ifdef _WIN32
#  include <windows.h>
#endif

int psp_perf_on;

static uint64_t g_ctr[PSP_PERF_N];
static uint64_t g_frames, g_frame_dt_sum, g_frame_dt_max, g_frame_last_us;
static uint64_t g_cb_gap_max, g_hold_max;
static uint32_t g_pgap[48];     /* intervals between two presents (the present call's return), 1 ms buckets, last = more */
static uint64_t g_pgap_last;
static uint32_t g_sgap[64];     /* intervals between two presents as the screen showed them (VK_KHR_present_wait), 0.5 ms buckets */
static FILE *g_file;
static pthread_t g_thr;
static volatile int g_stop, g_started;

void psp_perf_count(int which) {
    __atomic_fetch_add(&g_ctr[which], 1, __ATOMIC_RELAXED);
}

void psp_perf_present_done(uint64_t now_us) {
    uint64_t last = __atomic_exchange_n(&g_pgap_last, now_us, __ATOMIC_RELAXED);
    if (!last) return;
    uint64_t b = (now_us - last) / 1000u;
    __atomic_fetch_add(&g_pgap[b > 47 ? 47 : b], 1, __ATOMIC_RELAXED);
}

void psp_perf_shown_gap(uint64_t us) {
    uint64_t b = us / 500u;
    __atomic_fetch_add(&g_sgap[b > 63 ? 63 : b], 1, __ATOMIC_RELAXED);
}

void psp_perf_add(int which, uint64_t n) {
    __atomic_fetch_add(&g_ctr[which], n, __ATOMIC_RELAXED);
}

void psp_perf_frame(void) {
    uint64_t now = host_clock_us();
    if (g_frame_last_us) {
        uint64_t dt = now - g_frame_last_us;
        __atomic_fetch_add(&g_frame_dt_sum, dt, __ATOMIC_RELAXED);
        uint64_t m = __atomic_load_n(&g_frame_dt_max, __ATOMIC_RELAXED);
        while (dt > m && !__atomic_compare_exchange_n(&g_frame_dt_max, &m, dt, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    }
    g_frame_last_us = now;
    __atomic_fetch_add(&g_frames, 1, __ATOMIC_RELAXED);
}

void psp_perf_audio_cb(uint64_t gap_us) {
    psp_perf_count(PSP_PERF_CB);
    uint64_t m = __atomic_load_n(&g_cb_gap_max, __ATOMIC_RELAXED);
    while (gap_us > m && !__atomic_compare_exchange_n(&g_cb_gap_max, &m, gap_us, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

void psp_perf_hold(uint64_t us) {
    uint64_t m = __atomic_load_n(&g_hold_max, __ATOMIC_RELAXED);
    while (us > m && !__atomic_compare_exchange_n(&g_hold_max, &m, us, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static void emit_line(const char *s) {
    fputs(s, stderr);
    fflush(stderr);
    if (g_file) { fputs(s, g_file); fflush(g_file); }
#ifdef __ANDROID__
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", s);
    size_t n = strlen(tmp);
    if (n && tmp[n - 1] == '\n') tmp[n - 1] = 0;
    __android_log_write(ANDROID_LOG_INFO, "EmotionalSense", tmp);
#endif
}

void psp_perf_note(const char *fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (psp_perf_on) emit_line(line); else psp_log("%s", line);
}

static uint64_t g_gpu_sum[PSP_GPU_N], g_gpu_max[PSP_GPU_N];
void psp_perf_gpu(int stage, uint64_t ns) {
    if (stage < 0 || stage >= PSP_GPU_N) return;
    __atomic_fetch_add(&g_gpu_sum[stage], ns, __ATOMIC_RELAXED);
    uint64_t m = __atomic_load_n(&g_gpu_max[stage], __ATOMIC_RELAXED);
    while (ns > m && !__atomic_compare_exchange_n(&g_gpu_max[stage], &m, ns, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static uint64_t snap[PSP_PERF_N];

static void report(int n, uint64_t dt_us) {
    uint64_t cur[PSP_PERF_N];
    for (int i = 0; i < PSP_PERF_N; i++) cur[i] = __atomic_load_n(&g_ctr[i], __ATOMIC_RELAXED);
    double sec = dt_us / 1e6;
    #define D(i) ((double)(cur[i] - snap[i]) / sec)
    static uint64_t fr_snap, sw_snap;
    uint64_t fr = __atomic_load_n(&g_frames, __ATOMIC_RELAXED);
    uint64_t sum = __atomic_exchange_n(&g_frame_dt_sum, 0, __ATOMIC_RELAXED);
    uint64_t mx = __atomic_exchange_n(&g_frame_dt_max, 0, __ATOMIC_RELAXED);
    uint64_t gap = __atomic_exchange_n(&g_cb_gap_max, 0, __ATOMIC_RELAXED);
    uint64_t hold = __atomic_exchange_n(&g_hold_max, 0, __ATOMIC_RELAXED);
    uint64_t nfr = fr - fr_snap;
    uint64_t sw = psp_threadman_switches();
    uint64_t ab = 0, au = 0; uint32_t lmin = 0, lmax = 0;
    psp_audio_perf(&ab, &au, &lmin, &lmax);
    static uint64_t ab_snap, au_snap;
    uint64_t gs[PSP_GPU_N], gm[PSP_GPU_N];
    for (int i = 0; i < PSP_GPU_N; i++) {
        gs[i] = __atomic_exchange_n(&g_gpu_sum[i], 0, __ATOMIC_RELAXED);
        gm[i] = __atomic_exchange_n(&g_gpu_max[i], 0, __ATOMIC_RELAXED);
    }
    #define GA(i) (nfr ? gs[i] / 1e6 / (double)nfr : 0.0)
    #define GM(i) (gm[i] / 1e6)
    char line[1536];
    snprintf(line, sizeof line,
             "perf[%d]: vblank/s=%.1f switches/s=%.0f parks/s=%.0f park_to/s=%.0f baton_wake/s=%.0f "
             "baton_useless/s=%.0f handover_wait/s=%.0f preempt/s=%.0f hold_max_ms=%.1f frame_ms avg=%.2f max=%.2f | "
             "vk flush/s=%.0f full/s=%.0f gpu_wait_ms/s=%.1f up_MB/s=%.2f up_skip/s=%.0f rb_MB/s=%.2f rb_skip/s=%.0f present_MB/s=%.2f | "
             "present=%s shown/s=%.1f present_ms=%.2f wait_ms=%.2f ov_rb/s=%.1f pub_wait_ms/s=%.1f ov_calls/s=%.1f ov_reuse/s=%.1f ov_us/call=%.1f ov_ms/s=%.2f | "
             "gpu_ms/frame upload=%.2f/%.2f batch=%.2f/%.2f publish=%.2f/%.2f blit=%.2f/%.2f overlay=%.2f/%.2f (avg/max) | "
             "hfps extra/s=%.1f cpu_ms=%.2f gpu_ms/extra=%.2f fx_units/s=%.1f fx_frames/s=%.1f | "
             "audio blocks/s=%.0f underruns=%llu (+%llu) cb/s=%.0f cb_gap_max_ms=%.1f queue_ms min=%.1f max=%.1f\n",
             n, (double)nfr / sec, (double)(sw - sw_snap) / sec, D(PSP_PERF_PARK), D(PSP_PERF_PARK_TIMEOUT),
             D(PSP_PERF_BATON_WAKE), D(PSP_PERF_BATON_USELESS), D(PSP_PERF_HANDOVER_WAIT), D(PSP_PERF_PREEMPT), hold / 1000.0,
             nfr ? sum / 1000.0 / (double)nfr : 0.0, mx / 1000.0,
             D(PSP_PERF_VK_FLUSH), D(PSP_PERF_VK_FULL), D(PSP_PERF_VK_WAIT_US) / 1000.0, D(PSP_PERF_VK_UP_BYTES) / 1048576.0, D(PSP_PERF_VK_UP_SKIP),
             D(PSP_PERF_VK_RB_BYTES) / 1048576.0, D(PSP_PERF_VK_RB_SKIP), D(PSP_PERF_PRESENT_BYTES) / 1048576.0,
             psp_render_present_name(), D(PSP_PERF_PRESENTS),
             D(PSP_PERF_PRESENTS) > 0 ? D(PSP_PERF_PRESENT_US) / D(PSP_PERF_PRESENTS) / 1000.0 : 0.0,
             D(PSP_PERF_PRESENTS) > 0 ? D(PSP_PERF_PRESENT_WAIT_US) / D(PSP_PERF_PRESENTS) / 1000.0 : 0.0,
             D(PSP_PERF_OVERLAY_RB), D(PSP_PERF_PUB_WAIT_US) / 1000.0,
             D(PSP_PERF_OVERLAY_CALLS), D(PSP_PERF_OVERLAY_REUSE),
             D(PSP_PERF_OVERLAY_CALLS) > 0 ? D(PSP_PERF_OVERLAY_US) / D(PSP_PERF_OVERLAY_CALLS) : 0.0, D(PSP_PERF_OVERLAY_US) / 1000.0,
             GA(PSP_GPU_UPLOAD), GM(PSP_GPU_UPLOAD), GA(PSP_GPU_BATCH), GM(PSP_GPU_BATCH), GA(PSP_GPU_PUBLISH), GM(PSP_GPU_PUBLISH),
             GA(PSP_GPU_BLIT), GM(PSP_GPU_BLIT), GA(PSP_GPU_OVERLAY), GM(PSP_GPU_OVERLAY),
             D(PSP_PERF_HFPS_EXTRAS), D(PSP_PERF_HFPS_EXTRAS) > 0 ? D(PSP_PERF_HFPS_US) / D(PSP_PERF_HFPS_EXTRAS) / 1000.0 : 0.0,
             D(PSP_PERF_HFPS_EXTRAS) > 0 ? gs[PSP_GPU_REPLAY] / 1e6 / ((double)(cur[PSP_PERF_HFPS_EXTRAS] - snap[PSP_PERF_HFPS_EXTRAS])) : 0.0,
             D(PSP_PERF_HFPS_FX_UNITS), D(PSP_PERF_HFPS_FX_FRAMES),
             (double)(ab - ab_snap) / sec, (unsigned long long)au, (unsigned long long)(au - au_snap),
             D(PSP_PERF_CB), gap / 1000.0, lmin * 1000.0 / 44100.0, lmax * 1000.0 / 44100.0);
    emit_line(line);
    if (D(PSP_PERF_PRESENTS) > 0) {      /* where the presenter's wait_ms goes, per present; the guest's wait for the queue's lock */
        #define PD(i) (D(i) / D(PSP_PERF_PRESENTS) / 1000.0)
        snprintf(line, sizeof line, "perf-dp[%d]: fence_ms=%.2f acquire_ms=%.2f image_ms=%.2f present_call_ms=%.2f qlock_wait_ms/s=%.1f\n", n,
                 PD(PSP_PERF_DP_FENCE_US), PD(PSP_PERF_DP_ACQUIRE_US), PD(PSP_PERF_DP_IMAGE_US), PD(PSP_PERF_DP_CALL_US), D(PSP_PERF_QLOCK_US) / 1000.0);
        #undef PD
        emit_line(line);
    }
    #undef D
    #undef GA
    #undef GM
    {   /* the present-interval histogram of the second: "ms:count ..." (bucket = floor of the gap in ms) */
        char h[600]; size_t o = (size_t)snprintf(h, sizeof h, "perf-gaps[%d]:", n);
        for (int i = 0; i < 48 && o + 16 < sizeof h; i++) {
            uint32_t c = __atomic_exchange_n(&g_pgap[i], 0, __ATOMIC_RELAXED);
            if (c) o += (size_t)snprintf(h + o, sizeof h - o, " %d:%u", i, c);
        }
        snprintf(h + o, sizeof h - o, "\n");
        emit_line(h);
    }
    {   /* the same as the screen showed it, when EMOTIONALSENSE_PRESENT_WAIT=1: "ms:count", 0.5 ms buckets */
        char h[900]; size_t o = (size_t)snprintf(h, sizeof h, "perf-shown[%d]:", n);
        int any = 0;
        for (int i = 0; i < 64 && o + 16 < sizeof h; i++) {
            uint32_t c = __atomic_exchange_n(&g_sgap[i], 0, __ATOMIC_RELAXED);
            if (c) { o += (size_t)snprintf(h + o, sizeof h - o, " %.1f:%u", i * 0.5, c); any = 1; }
        }
        snprintf(h + o, sizeof h - o, "\n");
        if (any) emit_line(h);
    }
    memcpy(snap, cur, sizeof snap);
    fr_snap = fr; sw_snap = sw; ab_snap = ab; au_snap = au;
}

static void *reporter(void *arg) {
    (void)arg;
    uint64_t last = host_clock_us();
    int n = 0;
    while (!g_stop) {
        struct timespec ts = { 0, 100 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        uint64_t now = host_clock_us();
        if (g_stop || now - last < 1000000u) continue;
        n++;
        report(n, now - last);
        last = now;
        if (n % 10 == 0) {
            char top[400], th[300], line[800];
            psp_hle_perf_top(top, sizeof top, 1, 10);
            snprintf(line, sizeof line, "perf-top[%d] (last 10 s, calls by switches/timeouts): %s\n", n, top);
            emit_line(line);
            psp_threadman_perf_threads(th, sizeof th, 6);
            snprintf(line, sizeof line, "perf-threads[%d] (last 10 s, parks): %s\n", n, th);
            emit_line(line);
        }
    }
    return NULL;
}

void psp_perf_start(const char *file, int force) {
    if (g_started) return;
    const char *e = getenv("EMOTIONALSENSE_PERF");
    if (!force && !(e && e[0] && strcmp(e, "0"))) return;
    g_started = 1;
    if (file) g_file = fopen(file, "w");
    psp_perf_on = 1;
    emit_line("perf: on\n");
    pthread_create(&g_thr, NULL, reporter, NULL);
}

void psp_perf_stop(void) {
    if (!g_started) return;
    g_stop = 1;
    pthread_join(g_thr, NULL);
    char top[600], line[700];
    psp_hle_perf_top(top, sizeof top, 0, 10);
    snprintf(line, sizeof line, "perf-top[total] calls by switches/timeouts: %s\n", top);
    emit_line(line);
    snprintf(line, sizeof line,
             "perf-total: frames=%llu vk_flush=%llu full=%llu up_bytes=%llu up_skip=%llu rb_bytes=%llu rb_skip=%llu present_bytes=%llu\n",
             (unsigned long long)g_frames, (unsigned long long)g_ctr[PSP_PERF_VK_FLUSH], (unsigned long long)g_ctr[PSP_PERF_VK_FULL],
             (unsigned long long)g_ctr[PSP_PERF_VK_UP_BYTES], (unsigned long long)g_ctr[PSP_PERF_VK_UP_SKIP],
             (unsigned long long)g_ctr[PSP_PERF_VK_RB_BYTES], (unsigned long long)g_ctr[PSP_PERF_VK_RB_SKIP],
             (unsigned long long)g_ctr[PSP_PERF_PRESENT_BYTES]);
    emit_line(line);
    char th[300];
    psp_threadman_perf_threads(th, sizeof th, 8);
    snprintf(line, sizeof line, "perf-threads[total] parks since the last report: %s\n", th);
    emit_line(line);
    if (g_file) { fclose(g_file); g_file = NULL; }
    psp_perf_on = 0;
    g_started = 0;
}
