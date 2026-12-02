/* tex_compress.c -- BC7 encoder/decoder (mode 6 only) and the .estx pack file (round 41g). Written for this project.
 *
 * Mode 6 is one subset, RGBA endpoints of 7 bits plus one shared p-bit each (8 effective bits), 4-bit indices into
 * a 16-step ramp. It is the mode that fits what the pack holds: AI-upscaled art is smooth inside a 4x4 block, so a
 * single line through colour-and-alpha space describes a block well, and it carries alpha. Per block: a principal axis
 * through the 16 texels (power iteration on the 4x4 covariance), endpoints at the extremes of the projection, both
 * p-bits tried, nearest index per texel, then two rounds of least-squares endpoint refinement. */
#include "psprecomp/tex_compress.h"
#include "psprecomp/render.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

static const int k_w4[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };

size_t psp_estx_payload_size(int w, int h) {
    return (size_t)((w + 3) / 4) * (size_t)((h + 3) / 4) * 16u;
}

typedef struct { uint64_t lo, hi; } blk128;

static void put_bits(blk128 *b, int *pos, int n, uint32_t v) {
    for (int i = 0; i < n; i++, (*pos)++) {
        uint64_t bit = (v >> i) & 1u;
        if (*pos < 64) b->lo |= bit << *pos; else b->hi |= bit << (*pos - 64);
    }
}

static uint32_t get_bits(const blk128 *b, int *pos, int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; i++, (*pos)++) {
        uint64_t bit = *pos < 64 ? (b->lo >> *pos) & 1u : (b->hi >> (*pos - 64)) & 1u;
        v |= (uint32_t)bit << i;
    }
    return v;
}

typedef struct { int q[4]; int p; } ep_t;          /* 7-bit values and the p-bit; the 8-bit colour is (q << 1) | p */

static ep_t quant_ep(const float v[4]) {
    ep_t best = { { 0 }, 0 };
    float be = 1e30f;
    for (int pb = 0; pb < 2; pb++) {
        ep_t e;
        e.p = pb;
        float err = 0.f;
        for (int c = 0; c < 4; c++) {
            int q = (int)floorf((v[c] - (float)pb) * 0.5f + 0.5f);
            q = q < 0 ? 0 : q > 127 ? 127 : q;
            e.q[c] = q;
            const float d = (float)(q * 2 + pb) - v[c];
            err += d * d;
        }
        if (err < be) { be = err; best = e; }
    }
    return best;
}

static float assign(const float px[16][4], const ep_t *e0, const ep_t *e1, int idx[16]) {
    int c0[4], c1[4];
    for (int c = 0; c < 4; c++) { c0[c] = e0->q[c] * 2 + e0->p; c1[c] = e1->q[c] * 2 + e1->p; }
    int ramp[16][4];
    for (int i = 0; i < 16; i++)
        for (int c = 0; c < 4; c++) ramp[i][c] = (c0[c] * (64 - k_w4[i]) + c1[c] * k_w4[i] + 32) >> 6;
    float total = 0.f;
    for (int p = 0; p < 16; p++) {
        float be = 1e30f;
        int bi = 0;
        for (int i = 0; i < 16; i++) {
            float err = 0.f;
            for (int c = 0; c < 4; c++) { const float d = (float)ramp[i][c] - px[p][c]; err += d * d; }
            if (err < be) { be = err; bi = i; }
        }
        idx[p] = bi;
        total += be;
    }
    return total;
}

static void encode_block(const uint32_t blk[16], uint8_t out[16]) {
    float px[16][4], mean[4] = { 0, 0, 0, 0 };
    for (int p = 0; p < 16; p++)
        for (int c = 0; c < 4; c++) { px[p][c] = (float)((blk[p] >> (8 * c)) & 0xFFu); mean[c] += px[p][c] * (1.f / 16.f); }
    float cov[4][4] = { { 0 } };
    for (int p = 0; p < 16; p++)
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) cov[a][b] += (px[p][a] - mean[a]) * (px[p][b] - mean[b]);
    float ax[4] = { 1.f, 1.f, 1.f, 1.f };
    for (int it = 0; it < 8; it++) {
        float n[4] = { 0, 0, 0, 0 }, len = 0.f;
        for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) n[a] += cov[a][b] * ax[b];
        for (int a = 0; a < 4; a++) len += n[a] * n[a];
        len = sqrtf(len);
        if (len < 1e-6f) break;
        for (int a = 0; a < 4; a++) ax[a] = n[a] / len;
    }
    float tmin = 1e30f, tmax = -1e30f;
    for (int p = 0; p < 16; p++) {
        float t = 0.f;
        for (int c = 0; c < 4; c++) t += (px[p][c] - mean[c]) * ax[c];
        if (t < tmin) tmin = t;
        if (t > tmax) tmax = t;
    }
    if (tmin > tmax) tmin = tmax = 0.f;
    float lo[4], hi[4];
    for (int c = 0; c < 4; c++) {
        lo[c] = mean[c] + ax[c] * tmin; hi[c] = mean[c] + ax[c] * tmax;
        lo[c] = lo[c] < 0.f ? 0.f : lo[c] > 255.f ? 255.f : lo[c];
        hi[c] = hi[c] < 0.f ? 0.f : hi[c] > 255.f ? 255.f : hi[c];
    }
    ep_t e0 = quant_ep(lo), e1 = quant_ep(hi), b0 = e0, b1 = e1;
    int idx[16], bidx[16];
    float best = assign((const float (*)[4])px, &e0, &e1, idx);
    memcpy(bidx, idx, sizeof idx);
    for (int round = 0; round < 2; round++) {
        float a2 = 0.f, ab = 0.f, bb = 0.f, sa[4] = { 0, 0, 0, 0 }, sb[4] = { 0, 0, 0, 0 };
        for (int p = 0; p < 16; p++) {
            const float t = (float)k_w4[idx[p]] / 64.f, s = 1.f - t;
            a2 += s * s; ab += s * t; bb += t * t;
            for (int c = 0; c < 4; c++) { sa[c] += s * px[p][c]; sb[c] += t * px[p][c]; }
        }
        const float det = a2 * bb - ab * ab;
        if (fabsf(det) < 1e-4f) break;
        float nl[4], nh[4];
        for (int c = 0; c < 4; c++) {
            nl[c] = (sa[c] * bb - sb[c] * ab) / det;
            nh[c] = (a2 * sb[c] - ab * sa[c]) / det;
            nl[c] = nl[c] < 0.f ? 0.f : nl[c] > 255.f ? 255.f : nl[c];
            nh[c] = nh[c] < 0.f ? 0.f : nh[c] > 255.f ? 255.f : nh[c];
        }
        e0 = quant_ep(nl); e1 = quant_ep(nh);
        const float err = assign((const float (*)[4])px, &e0, &e1, idx);
        if (err < best) { best = err; b0 = e0; b1 = e1; memcpy(bidx, idx, sizeof idx); }
        else break;
    }
    /* the index of texel 0 has 3 bits: its top bit must be 0, else swap the endpoints and mirror the indices */
    if (bidx[0] >= 8) {
        ep_t t = b0; b0 = b1; b1 = t;
        for (int p = 0; p < 16; p++) bidx[p] = 15 - bidx[p];
    }
    blk128 b = { 0, 0 };
    int pos = 0;
    put_bits(&b, &pos, 7, 0x40u);                   /* mode 6: six zeros, then a one */
    for (int c = 0; c < 4; c++) { put_bits(&b, &pos, 7, (uint32_t)b0.q[c]); put_bits(&b, &pos, 7, (uint32_t)b1.q[c]); }
    put_bits(&b, &pos, 1, (uint32_t)b0.p);
    put_bits(&b, &pos, 1, (uint32_t)b1.p);
    for (int p = 0; p < 16; p++) put_bits(&b, &pos, p == 0 ? 3 : 4, (uint32_t)bidx[p]);
    for (int i = 0; i < 8; i++) { out[i] = (uint8_t)(b.lo >> (8 * i)); out[8 + i] = (uint8_t)(b.hi >> (8 * i)); }
}

void psp_bc7_encode(const uint32_t *rgba, int w, int h, uint8_t *out) {
    const int bw = (w + 3) / 4, bh = (h + 3) / 4;
    for (int by = 0; by < bh; by++)
        for (int bx = 0; bx < bw; bx++) {
            uint32_t blk[16];
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    const int sx = bx * 4 + x < w ? bx * 4 + x : w - 1, sy = by * 4 + y < h ? by * 4 + y : h - 1;
                    blk[y * 4 + x] = rgba[(size_t)sy * (size_t)w + (size_t)sx];
                }
            encode_block(blk, out + ((size_t)by * (size_t)bw + (size_t)bx) * 16u);
        }
}

int psp_bc7_decode(const uint8_t *in, int w, int h, uint32_t *rgba) {
    const int bw = (w + 3) / 4, bh = (h + 3) / 4;
    for (int by = 0; by < bh; by++)
        for (int bx = 0; bx < bw; bx++) {
            const uint8_t *s = in + ((size_t)by * (size_t)bw + (size_t)bx) * 16u;
            blk128 b = { 0, 0 };
            for (int i = 0; i < 8; i++) { b.lo |= (uint64_t)s[i] << (8 * i); b.hi |= (uint64_t)s[8 + i] << (8 * i); }
            int pos = 0;
            if (get_bits(&b, &pos, 7) != 0x40u) return -1;
            int q0[4], q1[4];
            for (int c = 0; c < 4; c++) { q0[c] = (int)get_bits(&b, &pos, 7); q1[c] = (int)get_bits(&b, &pos, 7); }
            const int p0 = (int)get_bits(&b, &pos, 1), p1 = (int)get_bits(&b, &pos, 1);
            for (int c = 0; c < 4; c++) { q0[c] = q0[c] * 2 + p0; q1[c] = q1[c] * 2 + p1; }
            for (int p = 0; p < 16; p++) {
                const int i = (int)get_bits(&b, &pos, p == 0 ? 3 : 4), wt = k_w4[i];
                uint32_t px = 0;
                for (int c = 0; c < 4; c++) px |= (uint32_t)((q0[c] * (64 - wt) + q1[c] * wt + 32) >> 6) << (8 * c);
                const int x = bx * 4 + (p & 3), y = by * 4 + (p >> 2);
                if (x < w && y < h) rgba[(size_t)y * (size_t)w + (size_t)x] = px;
            }
        }
    return 0;
}

/* ---- .estx ---------------------------------------------------------------------------------------------------- */

static void le32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

int psp_estx_write(const char *path, int format, int w, int h, const void *payload, size_t n) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s.part", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    uint8_t hd[16] = { 'E', 'S', 'T', 'X', (uint8_t)format, 0, 0, 0 };
    le32(hd + 8, (uint32_t)w);
    le32(hd + 12, (uint32_t)h);
    const int ok = fwrite(hd, 1, 16, f) == 16 && fwrite(payload, 1, n, f) == n;
    if (fclose(f) != 0 || !ok) { remove(tmp); return -1; }
    remove(path);                                   /* Windows cannot rename over a file */
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

int psp_estx_read(const char *path, int *format, int *w, int *h, void **payload, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint8_t hd[16];
    if (fread(hd, 1, 16, f) != 16 || memcmp(hd, "ESTX", 4) != 0) { fclose(f); return -1; }
    const int fmt = hd[4];
    const uint32_t W = rd32(hd + 8), H = rd32(hd + 12);
    if ((fmt != PSP_TEXFMT_BC7 && fmt != PSP_TEXFMT_ASTC4) || W == 0 || H == 0 || W > 16384 || H > 16384) { fclose(f); return -1; }
    const size_t need = psp_estx_payload_size((int)W, (int)H);
    void *buf = malloc(need);
    if (!buf || fread(buf, 1, need, f) != need) { free(buf); fclose(f); return -1; }
    fclose(f);
    *format = fmt; *w = (int)W; *h = (int)H; *payload = buf; *n = need;
    return 0;
}

/* ---- the whole directory --------------------------------------------------------------------------------------- */

#define COMPRESS_MAX 4096

typedef struct {
    const char *dir;
    int         format;
    int       (*skip)(uint64_t);
    char      (*names)[24];
    int         n, next, done, failed;
    pthread_mutex_t m;
} cjob;

static int hex_key(const char *name, uint64_t *key) {
    if (strlen(name) != 20 || strcmp(name + 16, ".png") != 0) return 0;
    uint64_t k = 0;
    for (int i = 0; i < 16; i++) {
        if (!isxdigit((unsigned char)name[i])) return 0;
        const int c = name[i];
        k = (k << 4) | (uint64_t)(c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
    }
    *key = k;
    return 1;
}

static void *compress_worker(void *arg) {
    cjob *j = arg;
    for (;;) {
        pthread_mutex_lock(&j->m);
        const int i = j->next < j->n ? j->next++ : -1;
        pthread_mutex_unlock(&j->m);
        if (i < 0) return NULL;
        char src[1024], dst[1024];
        snprintf(src, sizeof src, "%s/%s", j->dir, j->names[i]);
        snprintf(dst, sizeof dst, "%s/%.16s.estx", j->dir, j->names[i]);
        uint32_t *px = NULL;
        int w = 0, h = 0, ok = 0;
        if (psp_tex_png_read(src, &px, &w, &h) == 0) {
            const size_t n = psp_estx_payload_size(w, h);
            uint8_t *out = malloc(n);
            if (out) {
                psp_bc7_encode(px, w, h, out);
                ok = psp_estx_write(dst, PSP_TEXFMT_BC7, w, h, out, n) == 0;
                free(out);
            }
            free(px);
        }
        if (ok) remove(src);
        pthread_mutex_lock(&j->m);
        if (ok) j->done++; else j->failed++;
        pthread_mutex_unlock(&j->m);
    }
}

int psp_tex_compress_dir(const char *dir, int format, int threads, int (*skip)(uint64_t key), int *failed) {
    if (failed) *failed = 0;
    if (format != PSP_TEXFMT_BC7) return -1;
    char (*names)[24] = malloc((size_t)COMPRESS_MAX * 24u);
    if (!names) return -1;
    int n = 0;
#ifdef _WIN32
    char pat[1024];
    snprintf(pat, sizeof pat, "%s\\*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE hh = FindFirstFileA(pat, &fd);
    if (hh == INVALID_HANDLE_VALUE) { free(names); return -1; }
    do {
        uint64_t k;
        if (n < COMPRESS_MAX && hex_key(fd.cFileName, &k) && !(skip && skip(k))) snprintf(names[n++], 24, "%s", fd.cFileName);
    } while (FindNextFileA(hh, &fd));
    FindClose(hh);
#else
    DIR *d = opendir(dir);
    if (!d) { free(names); return -1; }
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        uint64_t k;
        if (n < COMPRESS_MAX && hex_key(de->d_name, &k) && !(skip && skip(k))) snprintf(names[n++], 24, "%s", de->d_name);
    }
    closedir(d);
#endif
    if (threads <= 0) {
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si); threads = (int)si.dwNumberOfProcessors;
#else
        threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    }
    if (threads < 1) threads = 1;
    if (threads > 32) threads = 32;
    cjob j = { dir, format, skip, names, n, 0, 0, 0, PTHREAD_MUTEX_INITIALIZER };
    pthread_t t[32];
    int started = 0;
    for (int i = 0; i < threads - 1 && i < n; i++)
        if (pthread_create(&t[started], NULL, compress_worker, &j) == 0) started++;
    compress_worker(&j);
    for (int i = 0; i < started; i++) pthread_join(t[i], NULL);
    free(names);
    if (failed) *failed = j.failed;
    return j.done;
}
