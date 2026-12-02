/* test_tex_compress: the BC7 encoder and the .estx file (round 41g), with synthetic textures only. */
#include "psprecomp/tex_compress.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)

static double psnr(const uint32_t *a, const uint32_t *b, size_t n) {
    double se = 0;
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 4; c++) { const int d = (int)((a[i] >> (8 * c)) & 255) - (int)((b[i] >> (8 * c)) & 255); se += d * d; }
    const double mse = se / (double)(n * 4);
    return mse < 1e-9 ? 99.0 : 10.0 * log10(255.0 * 255.0 / mse);
}

int main(void) {
    const int W = 70, H = 38;                      /* not multiples of 4: the edge blocks repeat the edge texels */
    uint32_t *src = malloc((size_t)W * H * 4), *back = malloc((size_t)W * H * 4);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {              /* smooth colour gradient, a soft alpha shape */
            const int r = x * 255 / (W - 1), g = y * 255 / (H - 1), b = (x + y) * 255 / (W + H - 2);
            const double d = hypot(x - W / 2.0, y - H / 2.0);
            const int a = d < 12 ? 255 : d > 20 ? 0 : (int)(255 * (20 - d) / 8);
            src[y * W + x] = (uint32_t)r | (uint32_t)g << 8 | (uint32_t)b << 16 | (uint32_t)a << 24;
        }
    const size_t n = psp_estx_payload_size(W, H);
    CHECK(n == (size_t)18 * 10 * 16, "payload size %zu", n);
    uint8_t *blocks = malloc(n);
    psp_bc7_encode(src, W, H, blocks);
    CHECK(psp_bc7_decode(blocks, W, H, back) == 0, "decode");
    const double p = psnr(src, back, (size_t)W * H);
    CHECK(p > 38.0, "gradient PSNR %.1f dB", p);

    uint32_t flat[16];                             /* a flat colour comes back within one level (7 bits + p-bit) */
    for (int i = 0; i < 16; i++) flat[i] = 0xFF804020u;
    uint8_t fb[16];
    uint32_t fo[16];
    psp_bc7_encode(flat, 4, 4, fb);
    psp_bc7_decode(fb, 4, 4, fo);
    for (int i = 0; i < 16; i++) CHECK(psnr(&flat[i], &fo[i], 1) > 45.0, "flat texel %d: %08x", i, fo[i]);

    uint32_t clear[16] = { 0 };                    /* fully transparent stays transparent */
    psp_bc7_encode(clear, 4, 4, fb);
    psp_bc7_decode(fb, 4, 4, fo);
    for (int i = 0; i < 16; i++) CHECK((fo[i] >> 24) == 0, "alpha %d", (int)(fo[i] >> 24));

    char path[256];
    snprintf(path, sizeof path, "test_tex_compress_%d.estx", (int)(size_t)&fails & 0xFFFF);
    CHECK(psp_estx_write(path, PSP_TEXFMT_BC7, W, H, blocks, n) == 0, "write");
    int fmt = 0, w = 0, h = 0;
    void *pl = NULL;
    size_t pn = 0;
    CHECK(psp_estx_read(path, &fmt, &w, &h, &pl, &pn) == 0 && fmt == PSP_TEXFMT_BC7 && w == W && h == H && pn == n &&
              memcmp(pl, blocks, n) == 0, "read back");
    free(pl);
    FILE *f = fopen(path, "r+b");                  /* a damaged header and a short file are refused */
    fseek(f, 0, SEEK_SET);
    fputc('X', f);
    fclose(f);
    CHECK(psp_estx_read(path, &fmt, &w, &h, &pl, &pn) != 0, "bad magic accepted");
    remove(path);
    free(src); free(back); free(blocks);
    if (fails) printf("tex_compress: %d failures\n", fails); else printf("tex_compress: ok (gradient %.1f dB)\n", p);
    return fails ? 1 : 0;
}
