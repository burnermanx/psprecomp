/* The extrapolation planner (hfps.h) on synthetic frames: a lane that scrolls, a still HUD, a menu slide. */
#include "psprecomp/hfps.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define REQUIRE(c) do { if (!(c)) { fprintf(stderr, "hfps: line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
static hfps_unit mk(uint64_t key, float x, float y, float w, float h) {
    hfps_unit u = { .key = key, .x0 = x, .y0 = y, .x1 = x + w, .y1 = y + h };
    return u;
}
int main(void) {
    const hfps_motion lane = { .active = 1, .vy = 3.587f, .line_y = 199.f };
    const hfps_motion none = { 0 };
    hfps_unit prev[3] = { mk(1, 176, 100.0f, 128, 2), mk(2, 0, 0, 480, 272), mk(3, 241, 150.0f, 31, 9) };
    hfps_unit cur[4]  = { mk(1, 176, 103.9f, 128, 2), mk(2, 0, 0, 480, 272), mk(3, 241, 153.0f, 31, 9), mk(3, 241, 0.0f, 31, 9) };
    /* the lane: the bar line (noise included) and the note take the model step, the still frame none, the new note none */
    REQUIRE(hfps_plan(cur, 4, prev, 3, &lane, 0) == 2);
    REQUIRE(cur[0].lane && fabsf(cur[0].sy - 3.587f) < 1e-4f && cur[0].sx == 0);
    REQUIRE(cur[1].sy == 0 && !cur[1].lane);
    REQUIRE(cur[2].lane);
    REQUIRE(cur[3].sy == 0 && !cur[3].has_d);
    /* half a vblank later; the cut: a unit whose centre is 1 px above the line stops at it */
    float s[2];
    hfps_shift(&cur[0], &lane, 0.5f, s);
    REQUIRE(fabsf(s[1] - 1.7935f) < 1e-3f);
    hfps_unit near = mk(3, 241, 193.5f, 31, 9);   /* centre 198, line 199 */
    near.lane = 1; near.sy = 3.587f;
    hfps_shift(&near, &lane, 1.0f, s);
    REQUIRE(fabsf(s[1] - 1.0f) < 1e-4f);
    near.y0 = 210; near.y1 = 219;                  /* already below the line: it falls on */
    hfps_shift(&near, &lane, 1.0f, s);
    REQUIRE(fabsf(s[1] - 3.587f) < 1e-4f);
    /* round 42e3: a long note's body cut by the lane's edge: the size changes every frame (a new key), one edge stays and the other moves by the
     * lane step; only that edge's vertices are shifted, and never past the edge that stays */
    {
        hfps_unit bp[2] = { mk(11, 273, 0.f, 31, 40.f), mk(12, 273, 100.f, 31, 107.f) }, bc[2] = { mk(21, 273, 0.f, 31, 44.5f), mk(22, 273, 103.9f, 31, 103.1f) };
        for (int i = 0; i < 2; i++) { bp[i].skey = 5; bc[i].skey = 5; }
        REQUIRE(hfps_plan(bc, 2, bp, 2, &lane, 0) == 2);
        REQUIRE(bc[0].grow == 2 && bc[0].lane && fabsf(bc[0].sy - 3.587f) < 1e-4f);     /* top stays at 0, the bottom edge moves */
        REQUIRE(bc[1].grow == 1 && bc[1].lane);                                          /* bottom stays at 207, the top edge moves */
        REQUIRE(fabsf(hfps_vtx_dy(&bc[0], 1.f, 0.f, 3.587f)) < 1e-6f && fabsf(hfps_vtx_dy(&bc[0], 1.f, 44.5f, 3.587f) - 3.587f) < 1e-4f);
        REQUIRE(fabsf(hfps_vtx_dy(&bc[1], 1.f, 207.f, 3.587f)) < 1e-6f && fabsf(hfps_vtx_dy(&bc[1], 1.f, 103.9f, 3.587f) - 3.587f) < 1e-4f);
        REQUIRE(fabsf(hfps_vtx_dy(&bc[1], 40.f, 103.9f, 3.587f) - 103.1f) < 1e-3f);      /* the top edge stops at the bottom one */
        /* a unit whose both edges moved is the ordinary lane note, not a grower; a size change with no fixed edge matches nothing */
        hfps_unit np[1] = { mk(31, 273, 50.f, 31, 30.f) }, nc[1] = { mk(32, 273, 54.5f, 31, 33.f) };
        np[0].skey = nc[0].skey = 5;
        REQUIRE(hfps_plan(nc, 1, np, 1, &lane, 0) == 0 && !nc[0].grow);
    }
    /* round 0.3.1: a tail cap entering at the top has the key of another note's bottom cap and comes first in the list: it must not take that
     * cap's match (a 59 px "step"); the cap that really moved by the lane step keeps it */
    {
        hfps_unit sp[1] = { mk(41, 311, 61.875f, 67, 2) }, sc[2] = { mk(41, 311, 3.f, 67, 2), mk(41, 311, 66.625f, 67, 2) };
        sp[0].skey = sc[0].skey = sc[1].skey = 6;
        hfps_motion m = { .active = 1, .vy = 4.671f, .line_y = 199.f };
        REQUIRE(hfps_plan(sc, 2, sp, 1, &m, 0) == 2 && !sc[0].has_d && sc[1].has_d && sc[1].lane && fabsf(sc[1].sy - 4.671f) < 1e-4f);   /* the entering cap is a newborn lane unit */
    }
    /* round 0.3.1: a body that reaches the bottom clamp (207 = 199 + 8): the frame it gets there (its bottom moved less than a step) its top edge
     * moves and the bottom stays; the frame before, with the bottom going to cross it, both edges move and the bottom stops at the clamp */
    {
        hfps_unit bp[1] = { mk(51, 311, 143.4f, 67, 61.66f) }, bc[1] = { mk(52, 311, 147.9f, 67, 59.1f) };
        bp[0].skey = bc[0].skey = 7;
        REQUIRE(hfps_plan(bc, 1, bp, 1, &lane, 0) == 1 && bc[0].grow == 1 && bc[0].lane);
        hfps_unit b3[1] = { mk(56, 311, 103.9f, 67, 103.1f) };     /* the same, by a full step (matched loosely by size): still a top-edge grower */
        hfps_unit b4[1] = { mk(57, 311, 100.f, 67, 103.1f) };
        b3[0].skey = b4[0].skey = 9;
        REQUIRE(hfps_plan(b3, 1, b4, 1, &lane, 0) == 1 && b3[0].grow == 1);
        hfps_unit f0[1] = { mk(58, 311, 0.f, 67, 203.f) }, f1[1] = { mk(59, 311, 0.f, 67, 207.f) };     /* spans the lane now: still */
        f0[0].skey = f1[0].skey = 10;
        REQUIRE(hfps_plan(f1, 1, f0, 1, &lane, 0) == 0 && f1[0].has_d && !f1[0].lane && f1[0].sy == 0.f);
        hfps_unit c2[1] = { mk(54, 311, 105.f, 67, 100.f) }, p2[1] = { mk(55, 311, 100.f, 67, 100.f) };
        p2[0].skey = c2[0].skey = 8;
        REQUIRE(hfps_plan(c2, 1, p2, 1, &lane, 0) == 1 && c2[0].grow == 3 && fabsf(c2[0].capy - 207.f) < 1e-4f);
        REQUIRE(fabsf(hfps_vtx_dy(&c2[0], 1.f, 105.f, 3.587f) - 3.587f) < 1e-4f && fabsf(hfps_vtx_dy(&c2[0], 1.f, 205.f, 3.587f) - 2.f) < 1e-4f);
        /* CE-KR hold-note body clamped at y1=215.5 (above bottom cap 215.5..220) must still match grow == 1 */
        const hfps_motion ce_lane = { .active = 1, .vy = 2.002f, .line_y = 199.f };
        hfps_unit hp[1] = { mk(58, 273, 93.688f, 32, 121.812f) }, hc[1] = { mk(59, 273, 95.688f, 32, 119.812f) };
        hp[0].skey = hc[0].skey = 12;
        REQUIRE(hfps_plan(hc, 1, hp, 1, &ce_lane, 0) == 1 && hc[0].grow == 1 && hc[0].lane);
        /* key beam below the bottom clamp (y1=220 > line_y+18) shrinking 10 px/vb at high vy must not be classified as grow */
        const hfps_motion fast_lane = { .active = 1, .vy = 8.0f, .line_y = 199.f };
        hfps_unit kp[1] = { mk(58, 174, 0.f, 33, 220.f) }, kc[1] = { mk(59, 174, 10.f, 33, 210.f) };
        kp[0].skey = kc[0].skey = 11;
        REQUIRE(hfps_plan(kc, 1, kp, 1, &fast_lane, 0) == 0 && !kc[0].grow && !kc[0].lane && kc[0].sy == 0.f);
        /* guest-repeated frame on active lane (dy==0 while prev had lane=1): carry forward lane=1 so extra never snaps back */
        hfps_unit rp[1] = { mk(60, 174, 29.062f, 33, 9.f) }, rc[1] = { mk(60, 174, 29.062f, 33, 9.f) };
        rp[0].lane = 1; rp[0].sy = ce_lane.vy;
        REQUIRE(hfps_plan(rc, 1, rp, 1, &ce_lane, 0) == 1 && rc[0].lane && fabsf(rc[0].sy - ce_lane.vy) < 1e-4f);
    }
    /* round 0.3.1-b: the bar line is alone of its texture on the lane: a frame later (or ten) a new one entering at the top, even still clipped
     * (y1 < 0), moves with the lane at once; another width or height with the same texture (a HUD piece) does not */
    {
        hfps_unit bp[1] = { mk(61, 176, 55.f, 128, 1) }, bc[1] = { mk(61, 176, 59.7f, 128, 1) };
        bp[0].skey = bc[0].skey = 77;
        REQUIRE(hfps_plan(bc, 1, bp, 1, &lane, 0) == 1 && bc[0].lane);
        hfps_unit np[1] = { mk(62, 100, 100.f, 10, 10) }, nc[3] = { mk(61, 176, -0.75f, 128, 1), mk(63, 170, 2.f, 128, 1), mk(61, 176, 3.f, 128, 4) };
        np[0].skey = nc[0].skey = nc[1].skey = nc[2].skey = 77;
        REQUIRE(hfps_plan(nc, 3, np, 1, &lane, 0) == 1 && nc[0].lane && fabsf(nc[0].sy - 3.587f) < 1e-4f && !nc[1].lane && !nc[2].lane);
    }
    /* without motion and without generic nothing moves */
    REQUIRE(hfps_plan(cur, 4, prev, 3, &none, 0) == 0);
    /* a menu slide: a step repeated in two frames in a row is kept, a first step is not */
    hfps_unit m0[1] = { mk(7, 10, 50, 40, 20) }, m1[1] = { mk(7, 14, 50, 40, 20) }, m2[1] = { mk(7, 18, 50, 40, 20) };
    REQUIRE(hfps_plan(m1, 1, m0, 1, &none, 1) == 0 && m1[0].has_d && m1[0].dx == 4.f);
    REQUIRE(hfps_plan(m2, 1, m1, 1, &none, 1) == 1 && fabsf(m2[0].sx - 4.f) < 1e-4f && !m2[0].lane);
    /* a jump is not a mover */
    hfps_unit j0[1] = { mk(9, 0, 0, 10, 10) }, j1[1] = { mk(9, 300, 0, 10, 10) };
    REQUIRE(hfps_plan(j1, 1, j0, 1, &none, 1) == 0 && !j1[0].has_d);
    /* effects: the same sprite (same ekey) that grew and faded is one; a still one, a 1 px bob, a flipbook (other ekey) and a
     * key whose count changed are not */
    hfps_vtx pv[8] = { 0 }, cv[8] = { 0 };
    hfps_unit pu[4] = { 0 }, cu[4] = { 0 };
    for (int i = 0; i < 4; i++) {
        pu[i].first = cu[i].first = (uint32_t)(i * 2); pu[i].count = cu[i].count = 2;
        pu[i].ekey = cu[i].ekey = 100 + (uint64_t)i;
        pv[i * 2].x = cv[i * 2].x = 10.f * (float)i; pv[i * 2 + 1].x = cv[i * 2 + 1].x = 10.f * (float)i + 16.f;
        pv[i * 2].rgba = pv[i * 2 + 1].rgba = cv[i * 2].rgba = cv[i * 2 + 1].rgba = 0xFFFFFFFFu;
    }
    cv[1].x += 8.f; cv[0].rgba = cv[1].rgba = 0x80FFFFFFu;     /* unit 0: wider and half transparent */
    cv[2].y += 1.f; cv[3].y += 1.f;                            /* unit 1: 1 px bob */
    cu[2].ekey = 999;                                          /* unit 2: another texture region now */
    /* unit 3 unchanged */
    REQUIRE(hfps_effects(cu, 4, pu, 4, cv, pv) == 1);
    REQUIRE(cu[0].eff && cu[0].pfirst == 0 && !cu[1].eff && !cu[2].eff && !cu[3].eff);
    cu[3].ekey = cu[2].ekey = cu[1].ekey = cu[0].ekey;         /* four of a key now, one before: count differs, nothing matched */
    REQUIRE(hfps_effects(cu, 4, pu, 4, cv, pv) == 0);
    /* HUD/combo digit bounce (3.0x speed, vy=5.045): stationary -> +20 jump -> -7/-6 up -> +5 settle -> 0 still must never become lane=1 */
    hfps_motion fast = { 1, 5.045f, 199.f };
    hfps_unit cb0[1] = { mk(77, 209, 39, 36, 44) };
    hfps_unit cb1[1] = { mk(77, 209, 39, 36, 44) };
    REQUIRE(hfps_plan(cb1, 1, cb0, 1, &fast, 0) == 0 && cb1[0].has_d && !cb1[0].lane);
    hfps_unit cb2[1] = { mk(77, 209, 59, 36, 44) };
    REQUIRE(hfps_plan(cb2, 1, cb1, 1, &fast, 0) == 0 && !cb2[0].lane);
    hfps_unit cb3[1] = { mk(77, 209, 45, 36, 44) };
    REQUIRE(hfps_plan(cb3, 1, cb2, 1, &fast, 0) == 0 && !cb3[0].lane);
    hfps_unit cb4[1] = { mk(77, 209, 39, 36, 44) };
    REQUIRE(hfps_plan(cb4, 1, cb3, 1, &fast, 0) == 0 && !cb4[0].lane);
    hfps_unit cb5[1] = { mk(77, 209, 44, 36, 44) };
    REQUIRE(hfps_plan(cb5, 1, cb4, 1, &fast, 0) == 0 && !cb5[0].lane);
    hfps_unit cb6[1] = { mk(77, 209, 41, 36, 44) };
    REQUIRE(hfps_plan(cb6, 1, cb5, 1, &fast, 0) == 0 && !cb6[0].lane);
    hfps_unit cb7[1] = { mk(77, 209, 41, 36, 44) };
    REQUIRE(hfps_plan(cb7, 1, cb6, 1, &fast, 0) == 0 && !cb7[0].lane);
    /* marked notes: the quad drawn from that address as that rectangle gets its place once; anything else does not */
    hfps_mark mk1 = { 0x4803A708u, 174, 26.667f, 207, 35.667f, { { 27, 36 }, { 199, 208 }, -1e6f, 5.f, 1000 } };
    hfps_place pl;
    float yy[2];
    hfps_mark_put(&mk1);
    REQUIRE(!hfps_mark_take(0x0803A708u, 174, 26.688f, 207, 35.688f, &pl));      /* off */
    hfps_exact = 1;
    REQUIRE(!hfps_mark_take(0x0803A708u, 174, 40, 207, 49, &pl) && !hfps_mark_take(0x0803A7ECu, 174, 26.688f, 207, 35.688f, &pl));
    REQUIRE(hfps_mark_take(0x0803A708u, 174, 26.688f, 207, 35.688f, &pl) && !hfps_mark_take(0x0803A708u, 174, 26.688f, 207, 35.688f, &pl));
    hfps_place_at(&pl, 1.5f, yy);
    REQUIRE(fabsf(yy[0] - 34.5f) < 1e-4f && fabsf(yy[1] - 43.5f) < 1e-4f);
    hfps_place_at(&pl, 100.f, yy);                                                /* stops at the line */
    REQUIRE(yy[0] == 199 && yy[1] == 208);
    hfps_unit la[1] = { mk(3, 241, 150, 31, 9) }, lb[1] = { mk(3, 241, 153, 31, 9) };
    REQUIRE(hfps_plan(lb, 1, la, 1, &lane, 0) == 0);                              /* nothing is guessed for a note any more */
    puts("hfps: ok");
    return 0;
}
