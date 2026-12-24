/* psprecomp -- performance log (EMOTIONALSENSE_PERF=1).
 *
 * One line per second with what the scheduler and the audio sink did, for
 * diagnosing a slow or crackling run on a machine nobody can attach a
 * debugger to (an Android phone). It costs one relaxed atomic add per event
 * and nothing at all when off. Lines go to stderr (logcat on Android) and,
 * when a file is given, to that file. See docs/diagnostics.md. */
#ifndef PSPRECOMP_PERF_H
#define PSPRECOMP_PERF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

extern int psp_perf_on;                 /* read this before counting */

/* Start the reporter thread if EMOTIONALSENSE_PERF is set (or `force`).
 * `file` may be NULL; it is opened for append (truncated on start). */
void psp_perf_start(const char *file, int force);
void psp_perf_stop(void);               /* prints the cumulative top calls */

/* Counters (call only when psp_perf_on). */
void psp_perf_count(int which);
void psp_perf_shown_gap(uint64_t us);          /* the screen showed a present this long after the one before (present_wait diagnostic) */
void psp_perf_present_done(uint64_t now_us);   /* a present call returned: the interval to the last one goes in the histogram */
void psp_perf_add(int which, uint64_t n);
enum {
    PSP_PERF_SWITCH,        /* baton acquired by a thread that was waiting */
    PSP_PERF_PARK,          /* a guest call gave the CPU away */
    PSP_PERF_PARK_TIMEOUT,  /* ... and woke by the real-time cap, not a wakeup */
    PSP_PERF_BATON_WAKE,    /* a host thread woke from the baton condition */
    PSP_PERF_BATON_USELESS, /* ... and found the baton still taken */
    PSP_PERF_HANDOVER_WAIT, /* a parker waited for a handover */
    PSP_PERF_CB,            /* audio device callbacks */
    PSP_PERF_VK_FLUSH,      /* renderer batches submitted (vk_flush with work) */
    PSP_PERF_VK_FULL,       /* ... whose touched rectangle was the whole frame */
    PSP_PERF_VK_UP_BYTES,   /* bytes copied guest -> staging (fb and z upload) */
    PSP_PERF_VK_UP_SKIP,    /* uploads skipped: the staging already held the region */
    PSP_PERF_VK_RB_BYTES,   /* bytes copied staging -> guest (write-back) */
    PSP_PERF_VK_RB_SKIP,    /* write-backs skipped: nothing was drawn into the region */
    PSP_PERF_PRESENT_BYTES, /* bytes copied for the window by psp_present */
    PSP_PERF_PRESENTS,      /* frames shown by the direct present */
    PSP_PERF_PRESENT_US,    /* ... time the presenter spent on them (acquire, vsync wait, submit) */
    PSP_PERF_PRESENT_WAIT_US, /* ... of which waiting: fences, acquire, the present call */
    PSP_PERF_OVERLAY_RB,    /* frames read back from the GPU for an overlay that patches the frame */
    PSP_PERF_VK_WAIT_US,    /* time vk_flush spent waiting for the GPU (fence + query), guest thread blocked */
    PSP_PERF_PREEMPT,       /* a loop back-edge gave the CPU to a thread of better priority */
    PSP_PERF_PUB_WAIT_US,   /* time the guest thread waited for the previous publish copy (the GPU finishing the frame before) */
    PSP_PERF_HFPS_EXTRAS,   /* extra frames shown (high fps) */
    PSP_PERF_HFPS_US,       /* ... presenter time spent on them, microseconds */
    PSP_PERF_HFPS_FX_UNITS, /* effect units interpolated, summed over the published frames */
    PSP_PERF_HFPS_FX_FRAMES,/* published frames that had effect units */
    PSP_PERF_OVERLAY_US,    /* time dp_overlay took (the overlay drawn, or its layer reused), microseconds */
    PSP_PERF_OVERLAY_CALLS, /* ... calls */
    PSP_PERF_OVERLAY_REUSE, /* ... of which reused the last layer (the overlay's generation had not changed) */
    PSP_PERF_DP_FENCE_US,   /* the parts of PRESENT_WAIT_US: the presenter's own earlier submits ... */
    PSP_PERF_DP_ACQUIRE_US, /* ... the acquire call ... */
    PSP_PERF_DP_IMAGE_US,   /* ... the screen showing the presents before (EMOTIONALSENSE_PRESENT_AHEAD) ... */
    PSP_PERF_DP_CALL_US,    /* ... the present call, made with the queue's lock held */
    PSP_PERF_QLOCK_US,      /* time submits outside the presenter's frame (the guest's, mostly) waited for the queue's lock */
    PSP_PERF_N
};
/* GPU time per stage (Vulkan timestamp queries, read once the fence has signalled): `ns` is one
 * measurement. The report shows the average per guest frame and the largest single one. */
enum { PSP_GPU_UPLOAD, PSP_GPU_BATCH, PSP_GPU_PUBLISH, PSP_GPU_BLIT, PSP_GPU_OVERLAY, PSP_GPU_REPLAY, PSP_GPU_N };
void psp_perf_gpu(int stage, uint64_t ns);
void psp_perf_frame(void);              /* once per guest vblank */
void psp_perf_audio_cb(uint64_t gap_us);
void psp_perf_hold(uint64_t us);        /* the baton was held this long without a handover (keeps the maximum) */

/* HLE side: which call is the running thread inside, so a park can be charged
 * to it. */
void psp_hle_perf_note(int kind);       /* kind: 0 = switch/park, 1 = timeout */
void psp_hle_perf_top(char *out, size_t cap, int delta, int n);
const char *psp_hle_perf_cur(uint64_t *us);   /* the current thread's firmware call, time spent in it */
void psp_hle_perf_took_cpu(void);              /* the calling thread took the CPU (baton) */
const char *psp_hle_perf_longest(uint64_t *us); /* its longest firmware call since, that kept the CPU */
void psp_threadman_perf_threads(char *out, size_t cap, int n);   /* guest threads that parked most since the last call */

/* One line to the performance log when it is on, else to the diagnostic log. */
void psp_perf_note(const char *fmt, ...);

/* src/platform.c: host scheduling hints for guest threads (no-ops off Android unless
 * EMOTIONALSENSE_PIN is set). `role` is only for the log. */
void psp_platform_boost_thread(const char *role);
void psp_platform_frame_work(uint64_t work_ns);   /* how long the main guest thread worked this frame */

#ifdef __cplusplus
}
#endif
#endif
