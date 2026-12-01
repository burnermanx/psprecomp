/* See include/psprecomp/hfps.h. */
#include "psprecomp/hfps.h"
#include <math.h>
#include <string.h>

#define MAX_STEP   64.0f      /* a unit that jumped further than this is a new thing, not a mover */
#define LANE_TOL   3.2f       /* the game recomputes the notes' positions each frame with ~0.7 px of noise */
#define STABLE_ABS 0.6f
#define STABLE_REL 0.12f
#define HASH_SIZE  2048
#define MAX_CHAIN  64
#define MAX_UNITS  16384

uint64_t hfps_key(uint64_t state, uint32_t nverts, float w, float h, float u0, float v0) {
    uint64_t k = state * 0x9E3779B97F4A7C15ull;
    const int32_t f[5] = { (int32_t)lroundf(w * 4.f), (int32_t)lroundf(h * 4.f), (int32_t)lroundf(u0 * 16.f),
                           (int32_t)lroundf(v0 * 16.f), (int32_t)nverts };
    for (int i = 0; i < 5; i++) { k ^= (uint32_t)f[i]; k *= 0x100000001B3ull; k ^= k >> 29; }
    return k ? k : 1;
}

static float absf(float a) { return a < 0 ? -a : a; }

int hfps_plan(hfps_unit *cur, int ncur, const hfps_unit *prev, int nprev, const hfps_motion *mo, int generic) {
    /* shortcut: fixed scratch, one planner at a time (the guest thread, under the journal lock) */
    static int16_t head[HASH_SIZE], next[MAX_UNITS];
    static uint8_t claimed[MAX_UNITS];
    for (int i = 0; i < ncur; i++) { cur[i].sx = cur[i].sy = 0; cur[i].has_d = 0; cur[i].lane = 0; cur[i].dx = cur[i].dy = 0; }
    const int lane_on = mo && mo->active && mo->vy > 0.05f;
    if (!prev || nprev <= 0 || (!lane_on && !generic)) return 0;
    if (nprev > MAX_UNITS) return 0;
    for (int i = 0; i < HASH_SIZE; i++) head[i] = -1;
    for (int i = 0; i < nprev; i++) {
        const unsigned h = (unsigned)(prev[i].key >> 7) & (HASH_SIZE - 1);
        next[i] = head[h]; head[h] = (int16_t)i; claimed[i] = 0;
    }
    int moved = 0;
    for (int i = 0; i < ncur; i++) {
        hfps_unit *u = &cur[i];
        const unsigned h = (unsigned)(u->key >> 7) & (HASH_SIZE - 1);
        int best = -1, chain = 0;
        float best_err = 1e30f, bdx = 0, bdy = 0;
        for (int j = head[h]; j >= 0 && chain < MAX_CHAIN; j = next[j], chain++) {
            const hfps_unit *p = &prev[j];
            if (claimed[j] || p->key != u->key) continue;
            const float dx = u->x0 - p->x0, dy = u->y0 - p->y0;
            if (absf(dx) > MAX_STEP || absf(dy) > MAX_STEP) continue;
            /* the nearest of the hypotheses: still, the lane, the step it had last time */
            float e = absf(dx) + absf(dy);
            if (lane_on) { const float el = absf(dx) + absf(dy - mo->vy); if (el < e) e = el; }
            if (p->has_d) { const float ep = absf(dx - p->dx) + absf(dy - p->dy); if (ep < e) e = ep; }
            if (e < best_err) { best_err = e; best = j; bdx = dx; bdy = dy; }
        }
        if (best < 0) continue;
        claimed[best] = 1;
        const hfps_unit *p = &prev[best];
        u->dx = bdx; u->dy = bdy; u->has_d = 1;
        if (absf(bdx) < 0.02f && absf(bdy) < 0.02f) continue;       /* still */
        if (lane_on && absf(bdx) <= 0.6f && absf(bdy - mo->vy) <= LANE_TOL && absf(bdy - mo->vy) < absf(bdy)) {
            u->sy = mo->vy; u->lane = 1; moved++;
            continue;
        }
        if (generic && p->has_d) {
            const float ex = absf(bdx - p->dx), ey = absf(bdy - p->dy);
            const float mag = absf(bdx) + absf(bdy);
            const float tol = STABLE_ABS > STABLE_REL * mag ? STABLE_ABS : STABLE_REL * mag;
            if (ex <= tol && ey <= tol && mag > 0.1f) {
                u->sx = (bdx + p->dx) * 0.5f; u->sy = (bdy + p->dy) * 0.5f; moved++;
            }
        }
    }
    return moved;
}

void hfps_shift(const hfps_unit *u, const hfps_motion *mo, float phi, float out[2]) {
    out[0] = u->sx * phi; out[1] = u->sy * phi;
    if (u->lane && mo && out[1] > 0) {
        /* a note is gone once judged: never past the judgment line (a unit already below it falls on) */
        const float cy = 0.5f * (u->y0 + u->y1), room = mo->line_y - cy;
        if (room >= 0 && out[1] > room) out[1] = room;
    }
}
