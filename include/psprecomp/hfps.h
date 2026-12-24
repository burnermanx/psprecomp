/* psprecomp -- extrapolation of moving sprites between two guest vblanks (high fps, round 42).
 *
 * The guest still runs at 59.94 Hz. The renderer keeps a journal of each frame's draws, cut into "units"
 * (one sprite quad, one pair of triangles). This file is the part that does not know Vulkan: it matches
 * the units of the frame just finished against the frame before and decides, per unit, how far it moves
 * in one guest vblank (hfps_unit.sx/sy, in 480x272 pixels), so the presenter can draw the frame again
 * at any time between two vblanks with the movers shifted by step * (time since the frame / vblank).
 *
 * Two sources of motion:
 *   - the lane: when the host knows the notes scroll (hfps_motion.active) a unit whose measured step
 *     is that speed (vy, pixels per vblank, downwards) moves at vy exactly; it is cut at the judgment line;
 *   - anything else (menus), only with `generic`: a unit that moved by the same step in two frames in a
 *     row keeps moving by it. The rest repeats.
 *
 * A host that knows the chart need not have its notes guessed: it marks each quad of the lane as the game writes it
 * (hfps_mark) with where its edges are at an exact time, and the presenter puts them where they are when the screen
 * shows the picture. With hfps_exact on, nothing is taken for a note but what is marked.
 */
#ifndef PSPRECOMP_HFPS_H
#define PSPRECOMP_HFPS_H

#include <stdint.h>

typedef struct { float x, y, z; uint32_t rgba; float u, v; } hfps_vtx;   /* the renderer's vertex */

/* Where a quad's top (0) and bottom (1) edges are: y + vy * vblanks since t_us, kept within lo..hi. */
typedef struct {
    float    y[2], hi[2], lo;   /* 480x272 pixels */
    float    vy;                /* pixels per guest vblank, downwards */
    uint64_t t_us;              /* the psp_clock_us() that y is for */
} hfps_place;

typedef struct {
    uint32_t vaddr;             /* guest address of the quad's first vertex */
    float    x0, y0, x1, y1;    /* the rectangle the game wrote there: an address used again by something else is not taken for the note */
    hfps_place at;
} hfps_mark;

typedef struct {
    uint64_t key;               /* identity: texture, state, size, texture coordinates */
    float    x0, y0, x1, y1;    /* bounding box of its vertices, 480x272 pixels */
    float    dx, dy;            /* measured step since the frame before (has_d) */
    float    sx, sy;            /* step per guest vblank to extrapolate with; 0 = repeat */
    uint32_t first, count;      /* its vertices in the journal */
    uint8_t  has_d;
    uint8_t  lane;              /* moves with the lane model: cut at the judgment line */
    uint64_t skey;              /* texture, state and vertex count only (round 42e2: a sprite whose drawn size or texture rectangle changed a little) */
    uint64_t ekey;              /* identity without the size: texture, state, texture coordinates (a sprite that scales keeps it) */
    uint32_t pfirst;            /* eff: where the same unit's vertices were in the frame before */
    uint8_t  eff;               /* an effect: position, size or colour changed since the frame before, drawn between the two */
    uint8_t  grow;              /* round 42e3: a long note's body cut by the lane's edge: 1 = its top edge (y0) moves and the bottom stays, 2 = the bottom edge (y1) moves and the top stays; only the moving edge's vertices are shifted (sy per vblank); 3 (round 0.3.1) = both edges move but the bottom one stops at `capy` (a body about to reach the lane's bottom clamp) */
    float    capy;              /* grow 3: the lane's bottom clamp, pixels */
    uint32_t vaddr;             /* guest address of the first vertex of its draw */
    uint8_t  exact;             /* marked by the host: `at` says where it is, the planner leaves it alone */
    hfps_place at;
} hfps_unit;

typedef struct {
    int   active;               /* the notes are scrolling (a song is playing, not paused) */
    float vy;                   /* lane step per vblank, pixels, downwards */
    float line_y;               /* judgment line */
} hfps_motion;

/* Decide the steps of `cur` from `prev` (the frame before; NULL or 0 units = none). Returns how many
 * units got a step. Units are matched by key, nearest step first. */
int hfps_plan(hfps_unit *cur, int ncur, const hfps_unit *prev, int nprev, const hfps_motion *mo, int generic);

/* The host's side, any guest thread: hfps_exact = 1 while it marks its lane, then one hfps_mark_put per quad before the GE draws it. */
extern int hfps_exact;
void hfps_mark_put(const hfps_mark *m);
/* The renderer's side: the mark of a quad drawn from `vaddr` as this rectangle, once. 0 = not marked. */
int hfps_mark_take(uint32_t vaddr, float x0, float y0, float x1, float y1, hfps_place *out);
/* The two edges `vb` guest vblanks after at.t_us. */
void hfps_place_at(const hfps_place *p, float vb, float out[2]);

/* Effects (round 42c): which units of `cur` are the same sprite as one of `prev` whose position, size or colour
 * changed (the judgment, the combo), and so can be drawn between the two frames. A key must occur as many times in
 * both frames, among the units that are not the lane; the k-th of one is the k-th of the other. `vcur`/`vprev` are
 * the vertex arrays of the two frames (the renderer's vertex layout).
 * Sets eff and pfirst; returns how many. Units that moved by the lane model or a step are not effects. */
int hfps_effects(hfps_unit *cur, int ncur, const hfps_unit *prev, int nprev,
                 const hfps_vtx *vcur, const hfps_vtx *vprev);

/* The shift of `u` at phase `phi` (vblanks since the frame, 0..1): out[0] = x, out[1] = y. */
void hfps_shift(const hfps_unit *u, const hfps_motion *mo, float phi, float out[2]);

/* The vertical shift of one vertex of `u` at y `y` (before the shift), given the unit's shift `dy` from hfps_shift: that of the whole
 * unit, or for a `grow` unit only that of its moving edge (never past the edge that stays). */
float hfps_vtx_dy(const hfps_unit *u, float phi, float y, float dy);

/* The key of a unit (a hash of what is not its position). */
uint64_t hfps_key(uint64_t state, uint32_t nverts, float w, float h, float u0, float v0);

#endif
