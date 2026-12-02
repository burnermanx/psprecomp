/* tex_upscale.c -- real-time texture upscaler (round 41, U3): Lanczos-3, separable, on premultiplied colour (no dark halo on
 * translucent edges) and clamped to the alpha. Chosen over MMPX and Anime4K-lite by the study in docs/tex-upscale.md
 * (scripts/texup_study/). Written for this project. */
#include "psprecomp/tex_upscale.h"

#include <math.h>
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

int psp_tex_upscale(const uint32_t *src, int w, int h, int f, uint32_t *dst) {
    if (!src || !dst || w <= 0 || h <= 0 || (f != 2 && f != 4)) return -1;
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

