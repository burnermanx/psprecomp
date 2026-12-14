/* tex_upscale.c -- real-time texture upscaler (round 41, U3): Lanczos-3, separable, on premultiplied colour (no dark halo on
 * translucent edges) and clamped to the alpha. Chosen over MMPX and Anime4K-lite by the study in docs/tex-upscale.md
 * (scripts/texup_study/). Written for this project. */
#include "psprecomp/tex_upscale.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CH(p, c) (((p) >> (8 * (c))) & 0xFFu)

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

/* straight RGBA from premultiplied float channels (0..255) */
static uint32_t pack_unpre(float r, float g, float b, float a) {
    a = a < 0.f ? 0.f : a > 255.f ? 255.f : a;
    uint32_t R = 0, G = 0, B = 0;
    if (a >= 0.5f) {
        const float inv = 255.f / a;
        R = (uint32_t)clampi((int)(r * inv + 0.5f), 0, 255);
        G = (uint32_t)clampi((int)(g * inv + 0.5f), 0, 255);
        B = (uint32_t)clampi((int)(b * inv + 0.5f), 0, 255);
    }
    return R | (G << 8) | (B << 16) | ((uint32_t)(a + 0.5f) << 24);
}

static float lz(float x) {
    if (x == 0.f) return 1.f;
    if (x <= -3.f || x >= 3.f) return 0.f;
    const float px = 3.14159265358979f * x;
    return 3.f * sinf(px) * sinf(px / 3.f) / (px * px);
}

typedef struct { int first; float w[6]; } lz_phase;

static void lz_phases(int f, lz_phase *ph) {
    for (int p = 0; p < f; p++) {
        const float c = ((float)p + 0.5f) / (float)f - 0.5f;   /* source position of this phase, relative to texel x/f */
        const int fl = (int)floorf(c);
        ph[p].first = fl - 2;
        float sum = 0.f;
        for (int k = 0; k < 6; k++) { ph[p].w[k] = lz(c - (float)(fl - 2 + k)); sum += ph[p].w[k]; }
        for (int k = 0; k < 6; k++) ph[p].w[k] /= sum;
    }
}

/* The colour key of the games' colour-keyed atlases (opaque #FF00FF, discarded by the GE Color Test). Filtering it would mix it into
 * the art beside it: the mix no longer matches the key and survives the test as a purple fringe. So the key texels are filled from
 * their neighbours before the filter and put back, whole, over their 4x4 footprint after it. */
#define KEY_RGBA 0xFFFF00FFu
#define KEY_PASSES 64

static int upscale_core(const uint32_t *src, int w, int h, int f, uint32_t *dst);

int psp_tex_upscale(const uint32_t *src, int w, int h, int f, uint32_t *dst) {
    if (!src || !dst || w <= 0 || h <= 0 || (f != 2 && f != 4)) return -1;
    const size_t n = (size_t)w * (size_t)h;
    size_t keys = 0;
    for (size_t i = 0; i < n; i++) keys += src[i] == KEY_RGBA;
    if (keys == 0) return upscale_core(src, w, h, f, dst);
    uint32_t *fill = malloc(n * sizeof *fill);
    uint8_t *todo = malloc(n);
    if (!fill || !todo) { free(fill); free(todo); return -1; }
    memcpy(fill, src, n * sizeof *fill);
    for (size_t i = 0; i < n; i++) todo[i] = src[i] == KEY_RGBA;
    for (int pass = 0; pass < KEY_PASSES && keys; pass++) {   /* leftovers (a texture that is all key) stay as they are */
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * (size_t)w + (size_t)x;
            if (!todo[i]) continue;
            uint32_t sum[4] = {0, 0, 0, 0}; int cnt = 0;
            const int nb[4][2] = {{x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}};
            for (int k = 0; k < 4; k++) {
                if (nb[k][0] < 0 || nb[k][0] >= w || nb[k][1] < 0 || nb[k][1] >= h) continue;
                const size_t j = (size_t)nb[k][1] * (size_t)w + (size_t)nb[k][0];
                if (todo[j]) continue;
                for (int c = 0; c < 4; c++) sum[c] += CH(fill[j], c);
                cnt++;
            }
            if (!cnt) continue;
            fill[i] = (sum[0] / cnt) | ((sum[1] / cnt) << 8) | ((sum[2] / cnt) << 16) | ((sum[3] / cnt) << 24);
            todo[i] = 0; keys--;
        }
    }
    int rc = upscale_core(fill, w, h, f, dst);
    if (rc == 0) {
        const int W = w * f;
        for (int y = 0; y < h * f; y++) for (int x = 0; x < W; x++)
            if (src[(size_t)(y / f) * (size_t)w + (size_t)(x / f)] == KEY_RGBA) dst[(size_t)y * (size_t)W + (size_t)x] = KEY_RGBA;
    }
    free(fill); free(todo);
    return rc;
}

static int upscale_core(const uint32_t *src, int w, int h, int f, uint32_t *dst) {
    const int W = w * f, H = h * f;
    float *tmp = malloc((size_t)W * (size_t)h * 4u * sizeof(float));
    float *pre = malloc((size_t)w * 4u * sizeof(float));
    if (!tmp || !pre) { free(tmp); free(pre); return -1; }
    lz_phase ph[4];
    lz_phases(f, ph);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const uint32_t p = src[(size_t)y * (size_t)w + (size_t)x];
            const float a = (float)CH(p, 3);
            const float k = a / 255.f;
            pre[x * 4 + 0] = (float)CH(p, 0) * k; pre[x * 4 + 1] = (float)CH(p, 1) * k;
            pre[x * 4 + 2] = (float)CH(p, 2) * k; pre[x * 4 + 3] = a;
        }
        float *o = tmp + (size_t)y * (size_t)W * 4u;
        for (int x = 0; x < W; x++) {
            const lz_phase *q = &ph[x % f];
            const int b = x / f + q->first;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < 6; k++) {
                const float *s = pre + clampi(b + k, 0, w - 1) * 4;
                const float wk = q->w[k];
                s0 += s[0] * wk; s1 += s[1] * wk; s2 += s[2] * wk; s3 += s[3] * wk;
            }
            o[x * 4 + 0] = s0; o[x * 4 + 1] = s1; o[x * 4 + 2] = s2; o[x * 4 + 3] = s3;
        }
    }
    for (int y = 0; y < H; y++) {
        const lz_phase *q = &ph[y % f];
        const int b = y / f + q->first;
        const float *rows[6];
        for (int k = 0; k < 6; k++) rows[k] = tmp + (size_t)clampi(b + k, 0, h - 1) * (size_t)W * 4u;
        for (int x = 0; x < W; x++) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < 6; k++) {
                const float *s = rows[k] + x * 4;
                const float wk = q->w[k];
                s0 += s[0] * wk; s1 += s[1] * wk; s2 += s[2] * wk; s3 += s[3] * wk;
            }
            const float a = s3 < 0.f ? 0.f : s3 > 255.f ? 255.f : s3;   /* colour never above its alpha (premultiplied) */
            dst[(size_t)y * (size_t)W + (size_t)x] = pack_unpre(fminf(s0, a), fminf(s1, a), fminf(s2, a), a);
        }
    }
    free(tmp); free(pre);
    return 0;
}

