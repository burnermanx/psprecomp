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
    /* without motion and without generic nothing moves */
    REQUIRE(hfps_plan(cur, 4, prev, 3, &none, 0) == 0);
    /* a menu slide: a step repeated in two frames in a row is kept, a first step is not */
    hfps_unit m0[1] = { mk(7, 10, 50, 40, 20) }, m1[1] = { mk(7, 14, 50, 40, 20) }, m2[1] = { mk(7, 18, 50, 40, 20) };
    REQUIRE(hfps_plan(m1, 1, m0, 1, &none, 1) == 0 && m1[0].has_d && m1[0].dx == 4.f);
    REQUIRE(hfps_plan(m2, 1, m1, 1, &none, 1) == 1 && fabsf(m2[0].sx - 4.f) < 1e-4f && !m2[0].lane);
    /* a jump is not a mover */
    hfps_unit j0[1] = { mk(9, 0, 0, 10, 10) }, j1[1] = { mk(9, 300, 0, 10, 10) };
    REQUIRE(hfps_plan(j1, 1, j0, 1, &none, 1) == 0 && !j1[0].has_d);
    puts("hfps: ok");
    return 0;
}
