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
enum {
    PSP_PERF_SWITCH,        /* baton acquired by a thread that was waiting */
    PSP_PERF_PARK,          /* a guest call gave the CPU away */
    PSP_PERF_PARK_TIMEOUT,  /* ... and woke by the real-time cap, not a wakeup */
    PSP_PERF_BATON_WAKE,    /* a host thread woke from the baton condition */
    PSP_PERF_BATON_USELESS, /* ... and found the baton still taken */
    PSP_PERF_HANDOVER_WAIT, /* a parker waited for a handover */
    PSP_PERF_CB,            /* audio device callbacks */
    PSP_PERF_N
};
void psp_perf_frame(void);              /* once per guest vblank */
void psp_perf_audio_cb(uint64_t gap_us);

/* HLE side: which call is the running thread inside, so a park can be charged
 * to it. */
void psp_hle_perf_note(int kind);       /* kind: 0 = switch/park, 1 = timeout */
void psp_hle_perf_top(char *out, size_t cap, int delta, int n);

#ifdef __cplusplus
}
#endif
#endif
