/* See include/psprecomp/hfps.h. */
#include "psprecomp/hfps.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define MAX_STEP   64.0f      /* a unit that jumped further than this is a new thing, not a mover */
#define LANE_TOL   3.2f       /* the game recomputes the notes' positions each frame with ~0.7 px of noise */
#define STABLE_ABS 0.6f
#define STABLE_REL 0.12f
#define HASH_SIZE  2048
#define MAX_CHAIN  64
#define MAX_UNITS  16384
#define GATE_ERR   16.0f      /* the first sweep of the matcher takes only candidates this near the unit's expected place */
#define SIG_TTL    600        /* plan calls (about 10 s of guest vblanks) a lane signature is remembered */
#define NEWBORN_Y  12.0f      /* a unit first seen with its top above this (just entered the lane) and the lane's texture moves with it */

uint64_t hfps_key(uint64_t state, uint32_t nverts, float w, float h, float u0, float v0) {
    uint64_t k = state * 0x9E3779B97F4A7C15ull;
    const int32_t f[5] = { (int32_t)lroundf(w * 4.f), (int32_t)lroundf(h * 4.f), (int32_t)lroundf(u0 * 16.f),
                           (int32_t)lroundf(v0 * 16.f), (int32_t)nverts };
    for (int i = 0; i < 5; i++) { k ^= (uint32_t)f[i]; k *= 0x100000001B3ull; k ^= k >> 29; }
    return k ? k : 1;
}

static float absf(float a) { return a < 0 ? -a : a; }

/* shortcut: one mark per 32 bytes of a 128 KiB window of the display list; a frame of lane quads (96 bytes of vertices each) past that needs a real table */
#define MARKS   4096u
#define MARK_TOL 0.07f        /* the renderer keeps 1/16 px of the vertices */
int hfps_exact = 0;
static hfps_mark g_marks[MARKS];
static pthread_mutex_t g_marks_m = PTHREAD_MUTEX_INITIALIZER;      /* the guest puts, the GE thread takes */

void hfps_mark_put(const hfps_mark *m) {
    pthread_mutex_lock(&g_marks_m);
    g_marks[(m->vaddr & 0x0FFFFFFFu) >> 5 & (MARKS - 1)] = *m;
    pthread_mutex_unlock(&g_marks_m);
}

int hfps_mark_take(uint32_t vaddr, float x0, float y0, float x1, float y1, hfps_place *out) {
    if (!hfps_exact || !vaddr) return 0;
    pthread_mutex_lock(&g_marks_m);
    hfps_mark *m = &g_marks[(vaddr & 0x0FFFFFFFu) >> 5 & (MARKS - 1)];
    const int ok = m->vaddr && !((m->vaddr ^ vaddr) & 0x0FFFFFFFu) && absf(m->x0 - x0) < MARK_TOL && absf(m->y0 - y0) < MARK_TOL &&
                   absf(m->x1 - x1) < MARK_TOL && absf(m->y1 - y1) < MARK_TOL;
    if (ok) { *out = m->at; m->vaddr = 0; }
    pthread_mutex_unlock(&g_marks_m);
    return ok;
}

void hfps_place_at(const hfps_place *p, float vb, float out[2]) {
    for (int i = 0; i < 2; i++) {
        float y = p->y[i] + p->vy * vb;
        if (y > p->hi[i]) y = p->hi[i];
        out[i] = y < p->lo ? p->lo : y;
    }
    if (out[1] < out[0]) out[1] = out[0];
}

int hfps_plan(hfps_unit *cur, int ncur, const hfps_unit *prev, int nprev, const hfps_motion *mo, int generic) {
    /* shortcut: fixed scratch, one planner at a time (the guest thread, under the journal lock) */
    static int16_t head[HASH_SIZE], next[MAX_UNITS], match_prev[MAX_UNITS];
    static uint8_t claimed[MAX_UNITS], done[MAX_UNITS];
    for (int i = 0; i < ncur; i++) { cur[i].sx = cur[i].sy = 0; cur[i].has_d = 0; cur[i].lane = 0; cur[i].dx = cur[i].dy = 0; cur[i].eff = 0; cur[i].grow = 0; cur[i].capy = 0; match_prev[i] = -1; }
    const int lane_on = !hfps_exact && mo && mo->active && mo->vy > 0.05f;
    if (!prev || nprev <= 0 || ncur <= 0 || (!lane_on && !generic)) return 0;
    if (nprev > MAX_UNITS || ncur > MAX_UNITS) return 0;
    for (int i = 0; i < HASH_SIZE; i++) head[i] = -1;
    for (int i = 0; i < nprev; i++) {
        const unsigned h = (unsigned)(prev[i].key >> 7) & (HASH_SIZE - 1);
        next[i] = head[h]; head[h] = (int16_t)i; claimed[i] = 0;
    }
    int moved = 0, unmatched = 0;
    static int off = -1;       /* EMOTIONALSENSE_HFPS_HOLD=0: the 42e planner, for comparison */
    if (off < 0) { const char *e = getenv("EMOTIONALSENSE_HFPS_HOLD"); off = e && *e == '0'; }
    memset(done, 0, (size_t)ncur);
    /* Round 42e2: pass 1 takes the units pass 0 did not match. The lane's note changed `key` (drawn size or texture coordinates, measured: the
     * same texture and a size within 0.25 px) in one frame of every 6 or 7, was then no mover, and the journal of that frame had none
     * (the present showed the raw frame, behind the extrapolated ones). Same texture and state (skey) and a size within 0.6 px: the same
     * sprite. A linear scan, so only when there are few of them. */
    /* Round 0.3.1: the matcher sweeps four times: key then loose (pass 1), each first with only the candidates whose error is plausible (GATE_ERR), then
     * with any. A long note whose tail cap enters at the top has the key of the cap at the bottom of another note, and as the first unit in the list it
     * took that cap's only match (an error of 59 px, inside MAX_STEP), leaving the cap that really moved with no match, so it stood still for a vblank
     * and jumped (measured in the lateral long notes of 3.2T/4.2T/6.2T, notes with only a few units of one texture). */
    static int v31_off = -1;   /* EMOTIONALSENSE_HFPS_V031=0: without the round 0.3.1 rules (gated sweeps, the bottom clamp), for comparison */
    if (v31_off < 0) { const char *e = getenv("EMOTIONALSENSE_HFPS_V031"); v31_off = e && *e == '0'; }
    int ndone0 = 0;
    for (int sweep = 0; sweep < 4; sweep++) {
    const int pass = sweep & 1, gated = sweep < 2;
    if ((off || v31_off) && gated) continue;
    if (sweep == 1) { for (int i = 0; i < ncur; i++) ndone0 += !done[i]; if (ndone0 > 64) continue; }
    for (int i = 0; i < ncur; i++) {
        hfps_unit *u = &cur[i];
        if (done[i] || (pass == 1 && (off || !u->skey || (!gated && unmatched > 64)))) continue;
        const unsigned h = (unsigned)(u->key >> 7) & (HASH_SIZE - 1);
        int best = -1, chain = 0;
        float best_err = 1e30f, bdx = 0, bdy = 0;
        for (int j = pass ? 0 : head[h]; j >= 0 && chain < (pass ? MAX_UNITS : MAX_CHAIN); j = pass ? (j + 1 < nprev ? j + 1 : -1) : next[j], chain++) {
            const hfps_unit *p = &prev[j];
            if (claimed[j]) continue;
            if (pass == 0 ? p->key != u->key
                          : p->skey != u->skey || absf((p->x1 - p->x0) - (u->x1 - u->x0)) > 0.6f || absf((p->y1 - p->y0) - (u->y1 - u->y0)) > 0.6f) continue;
            const float dx = u->x0 - p->x0, dy = u->y0 - p->y0;
            if (absf(dx) > MAX_STEP || absf(dy) > MAX_STEP) continue;
            /* the nearest of the hypotheses: still, the lane, the step it had last time */
            float e = absf(dx) + absf(dy);
            if (lane_on) { const float el = absf(dx) + absf(dy - mo->vy); if (el < e) e = el; }
            if (p->has_d) { const float ep = absf(dx - p->dx) + absf(dy - p->dy); if (ep < e) e = ep; }
            if (gated && e > GATE_ERR) continue;
            if (e < best_err) { best_err = e; best = j; bdx = dx; bdy = dy; }
        }
        if (best < 0) { if (sweep == 2) unmatched++; continue; }
        done[i] = 1;
        claimed[best] = 1;
        match_prev[i] = (int16_t)best;
        const hfps_unit *p = &prev[best];
        u->dx = bdx; u->dy = bdy; u->has_d = 1;
        if (absf(bdx) < 0.02f && absf(bdy) < 0.02f) continue;       /* still */
        const int prev_up_or_still = p->has_d && (p->dy < -0.5f || (!p->lane && absf(p->dy) < 0.5f));
        if (lane_on && absf(bdx) <= 0.6f && !prev_up_or_still && absf(bdy - mo->vy) <= LANE_TOL && absf(bdy - mo->vy) < absf(bdy)) {
            u->sy = mo->vy; u->lane = 1; moved++;
            continue;
        }
        if (!off && lane_on && absf(bdx) <= 0.6f && !prev_up_or_still && bdy > 1.5f * mo->vy) {
            /* the guest skipped frames (loaded machine): the note moved by 2 to 4 vblanks since the journal before; it still moves vy per vblank */
            const float k = floorf(bdy / mo->vy + 0.5f);
            if (k >= 2.f && k <= 4.f && absf(bdy - k * mo->vy) <= LANE_TOL) { u->sy = mo->vy; u->lane = 1; moved++; continue; }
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
    }
    /* Round 42e3: a long note's body is cut by the lane's edge (the game clamps its quad at the top of the screen while it enters, and at the
     * bottom while it is held or goes past): the clamped edge stays put, the other moves by the lane's step, so the size changes every frame and
     * no key matches. Left alone it repeated (or, as an "effect", lagged a frame behind the caps that do move): the body's edge was up to 2 vblanks
     * behind its own cap. Same texture and state, same columns, one edge exactly where it was and the other a lane step on: that edge moves. */
    static int grow_off = -1;  /* EMOTIONALSENSE_HFPS_GROW=0: without the long-note bodies' edge rule (the 42e2 planner), for comparison */
    if (grow_off < 0) { const char *e = getenv("EMOTIONALSENSE_HFPS_GROW"); grow_off = e && *e == '0'; }
    /* Round 0.3.1: where the game clamps a body at the bottom: the clamp the held bodies of the frame before sit on, else 8 px under the judgment line (207 with 199) */
    float clamp_y = mo ? mo->line_y + 8.f : 0.f;
    if (!off && !grow_off && lane_on) {
        for (int j = 0; j < nprev; j++) if (prev[j].grow == 1) clamp_y = prev[j].y1;
        int undone = 0;
        for (int i = 0; i < ncur; i++) undone += !done[i];
        for (int i = 0; i < ncur && undone <= 128; i++) {
            hfps_unit *u = &cur[i];
            if (done[i] || !u->skey) continue;
            int best = -1, bg = 0;
            float best_err = 1e30f;
            for (int j = 0; j < nprev; j++) {
                const hfps_unit *p = &prev[j];
                if (claimed[j] || p->skey != u->skey || absf(p->x0 - u->x0) > 0.6f || absf(p->x1 - u->x1) > 0.6f) continue;
                const float d0 = u->y0 - p->y0, d1 = u->y1 - p->y1;
                int g = 0; float e = 0;
                /* a body that has just grown to span the lane (top at 0, bottom on the clamp): nothing of it moves until its tail comes in */
                if (!v31_off && absf(d0) <= 0.05f && u->y0 <= 0.05f && absf(u->y1 - clamp_y) <= 0.05f && d1 >= -0.05f && d1 <= mo->vy + LANE_TOL) { g = 4; e = 0.f; }
                else if (absf(d1) <= 0.05f && (v31_off || u->y1 <= mo->line_y + 18.0f) && absf(d0 - mo->vy) <= LANE_TOL && d0 > 0.5f * mo->vy) { g = 1; e = absf(d0 - mo->vy); }
                else if (absf(d0) <= 0.05f && absf(d1 - mo->vy) <= LANE_TOL && d1 > 0.5f * mo->vy) { g = 2; e = absf(d1 - mo->vy); }
                /* the frame a body reaches the bottom clamp: its bottom edge got there (by up to a full step), its top edge moved by one */
                else if (!v31_off && absf(u->y1 - clamp_y) <= 0.05f && d1 >= -0.05f && d1 <= mo->vy + LANE_TOL && absf(d0 - mo->vy) <= LANE_TOL && d0 > 0.5f * mo->vy) { g = 1; e = absf(d0 - mo->vy); }
                if (g && e < best_err) { best_err = e; best = j; bg = g; }
            }
            if (best < 0) continue;
            claimed[best] = 1; done[i] = 1;
            if (bg == 4) { u->has_d = 1; continue; }
            u->dx = 0; u->dy = bg == 1 ? u->y0 - prev[best].y0 : u->y1 - prev[best].y1; u->has_d = 1;
            u->sy = mo->vy; u->lane = 1; u->grow = (uint8_t)bg; moved++;
        }
        /* a tall lane unit (a body: the notes' caps are under 16 px) that would pass the bottom clamp within the vblank: its bottom edge stops there */
        for (int i = 0; i < ncur; i++) {
            hfps_unit *u = &cur[i];
            if (v31_off || !u->lane || u->grow || u->y1 - u->y0 < 16.f) continue;
            if (absf(u->y1 - clamp_y) <= 0.05f) u->grow = 1;     /* matched as an ordinary mover though it sits on the clamp: only its top moves */
            else if (u->y1 < clamp_y && u->y1 + u->sy > clamp_y) { u->grow = 3; u->capy = clamp_y; }
        }
    }
    /* The first frame a piece of a note is on screen has no frame before to match: it sat still while the notes beside it moved (a long
     * note's cap or body entering at the top, measured 4.7 px behind at the end of the frame). One that enters at the top, with the texture
     * and state of a unit that moved with the lane in this same frame, is a lane unit too. */
    /* Round 0.3.1-b: the bar line (white, 128 x 1 px across the lane) is alone of its texture on the lane, so nothing moved with it in the frame it
     * appears (the rule needs a lane unit of the same texture in this frame), and it sat still one vblank, 4.7 px, then "jumped" (measured: every bar
     * line, first frame lane 0, next frame 4.75 px down). The signatures (texture and state, columns, height) of the short lane units are remembered
     * for a while: a new unit with one of them at the top of the screen (even just above it, still clipped) moves with the lane at once. A pop-up of
     * the HUD has other columns or another height. */
    static struct { uint64_t skey; float x0, x1, h; unsigned age; } sig[32];
    static unsigned tick;
    static uint8_t nb[MAX_UNITS];       /* became lane units just now (not evidence for the others) */
    static int v31b_off = -1;  /* EMOTIONALSENSE_HFPS_V031B=0: without the remembered signatures, for comparison */
    if (v31b_off < 0) { const char *e = getenv("EMOTIONALSENSE_HFPS_V031B"); v31b_off = e && *e == '0'; }
    tick++;
    if (!off && !grow_off && lane_on) {
        const int rem = !v31_off && !v31b_off;
        memset(nb, 0, (size_t)ncur);
        for (int i = 0; i < ncur; i++) {
            hfps_unit *u = &cur[i];
            if (done[i] || !u->skey || u->y0 > NEWBORN_Y) continue;
            int hit = 0;
            if (moved > 0 && u->y1 >= 0.f)
                for (int j = 0; j < ncur && !hit; j++) hit = cur[j].lane && !nb[j] && cur[j].skey == u->skey;
            for (int k = 0; rem && !hit && k < 32; k++)
                hit = sig[k].skey == u->skey && tick - sig[k].age < SIG_TTL && u->y0 > -NEWBORN_Y && absf(sig[k].x0 - u->x0) <= 1.f
                      && absf(sig[k].x1 - u->x1) <= 1.f && absf(sig[k].h - (u->y1 - u->y0)) <= 1.f;
            if (hit) { u->sy = mo->vy; u->lane = 1; nb[i] = 1; moved++; }
        }
        for (int i = 0; rem && i < ncur; i++) {
            const hfps_unit *u = &cur[i];
            if (!u->lane || !u->skey || u->grow || u->y1 - u->y0 >= 16.f) continue;   /* the bodies vary in height: they would fill the table */
            int k = 0, old = 0;
            for (; k < 32; k++) {
                if (sig[k].skey == u->skey && absf(sig[k].x0 - u->x0) <= 1.f && absf(sig[k].x1 - u->x1) <= 1.f && absf(sig[k].h - (u->y1 - u->y0)) <= 1.f) break;
                if (sig[k].age < sig[old].age) old = k;
            }
            if (k == 32) k = old;
            sig[k].skey = u->skey; sig[k].x0 = u->x0; sig[k].x1 = u->x1; sig[k].h = u->y1 - u->y0; sig[k].age = tick;
        }
    }
    if (moved == 0 && lane_on) {
        int frozen_lane = 0;
        for (int i = 0; i < ncur; i++) {
            if (match_prev[i] >= 0 && prev[match_prev[i]].lane &&
                cur[i].has_d && absf(cur[i].dx) < 0.02f && absf(cur[i].dy) < 0.02f)
                frozen_lane++;
        }
        if (frozen_lane > 0) {
            for (int i = 0; i < ncur; i++) {
                if (match_prev[i] < 0) continue;
                const hfps_unit *p = &prev[match_prev[i]];
                if (!p->lane || !cur[i].has_d || absf(cur[i].dx) >= 0.02f || absf(cur[i].dy) >= 0.02f) continue;
                cur[i].sy = mo->vy;
                cur[i].lane = 1;
                cur[i].grow = p->grow;
                cur[i].capy = p->capy;
                moved++;
            }
        }
    }
    return moved;
}

float hfps_vtx_dy(const hfps_unit *u, float phi, float y, float dy) {
    if (!u->grow) return dy;
    if (u->grow == 3) { const float lim = u->capy - y; return dy < lim ? dy : (lim > 0.f ? lim : 0.f); }
    const float s = u->sy * phi;
    if (u->grow == 1) return absf(y - u->y0) < 0.01f ? (s < u->y1 - u->y0 ? s : u->y1 - u->y0) : 0.f;
    return absf(y - u->y1) < 0.01f ? s : 0.f;
}

void hfps_shift(const hfps_unit *u, const hfps_motion *mo, float phi, float out[2]) {
    out[0] = u->sx * phi; out[1] = u->sy * phi;
    if (u->lane && !u->grow && mo && out[1] > 0) {
        /* a note is gone once judged: never past the judgment line (a unit already below it falls on) */
        const float cy = 0.5f * (u->y0 + u->y1), room = mo->line_y - cy;
        if (room >= 0 && out[1] > room) out[1] = room;
    }
}

#define FX_MIN_STEP 1.5f         /* below this and no colour step: the game's own 1 px bobbing, not an animation */
#define FX_MIN_COL  12           /* ... a colour channel step under this likewise */
#define FX_MAX_STEP 48.0f        /* a sprite that moved or grew by more than this in a vblank is a new thing */
typedef struct { uint64_t k; int i; } fx_ent;
static int fx_cmp(const void *a, const void *b) {
    const fx_ent *x = a, *y = b;
    return x->k < y->k ? -1 : x->k > y->k ? 1 : x->i - y->i;
}

int hfps_effects(hfps_unit *cur, int ncur, const hfps_unit *prev, int nprev,
                 const hfps_vtx *vcur, const hfps_vtx *vprev) {
    /* shortcut: fixed scratch, same single-planner rule as hfps_plan */
    static fx_ent ec[MAX_UNITS], ep[MAX_UNITS];
    for (int i = 0; i < ncur; i++) cur[i].eff = 0;
    if (!prev || nprev <= 0 || nprev > MAX_UNITS || ncur > MAX_UNITS) return 0;
    int nc = 0, np = 0, n = 0;
    for (int i = 0; i < ncur; i++)
        if (!cur[i].exact && !cur[i].lane && cur[i].sx == 0.f && cur[i].sy == 0.f && cur[i].ekey) ec[nc++] = (fx_ent){ cur[i].ekey, i };
    for (int i = 0; i < nprev; i++)
        if (!prev[i].exact && !prev[i].lane && prev[i].ekey) ep[np++] = (fx_ent){ prev[i].ekey, i };
    qsort(ec, (size_t)nc, sizeof *ec, fx_cmp);
    qsort(ep, (size_t)np, sizeof *ep, fx_cmp);
    int a = 0, b = 0;
    while (a < nc && b < np) {
        if (ec[a].k < ep[b].k) { a++; continue; }
        if (ec[a].k > ep[b].k) { b++; continue; }
        int ea = a, eb = b;
        while (ea < nc && ec[ea].k == ec[a].k) ea++;
        while (eb < np && ep[eb].k == ep[b].k) eb++;
        if (ea - a == eb - b) {
            for (int t = 0; t < ea - a; t++) {
                hfps_unit *u = &cur[ec[a + t].i];
                const hfps_unit *p = &prev[ep[b + t].i];
                if (u->count != p->count) continue;
                int diff = 0, far = 0, cdiff = 0;
                for (uint32_t k = 0; k < u->count; k++) {
                    const hfps_vtx *c = &vcur[u->first + k], *o = &vprev[p->first + k];
                    if (absf(c->x - o->x) > FX_MAX_STEP || absf(c->y - o->y) > FX_MAX_STEP) far = 1;
                    if (absf(c->x - o->x) >= FX_MIN_STEP || absf(c->y - o->y) >= FX_MIN_STEP) diff = 1;
                    for (int sft = 0; sft < 32; sft += 8) {
                        const int d = (int)((c->rgba >> sft) & 0xFF) - (int)((o->rgba >> sft) & 0xFF);
                        if (d >= FX_MIN_COL || -d >= FX_MIN_COL) cdiff = 1;
                    }
                }
                if ((diff || cdiff) && !far) { u->eff = 1; u->pfirst = p->first; n++; }
            }
        }
        a = ea; b = eb;
    }
    return n;
}
