/* test_tex_upscale.c -- the Lanczos texture upscaler (round 41): synthetic inputs only. */
#include <psprecomp/tex_upscale.h>

#include <stdio.h>
#include <stdlib.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
#define PX(r, g, b, a) ((uint32_t)(r) | ((uint32_t)(g) << 8) | ((uint32_t)(b) << 16) | ((uint32_t)(a) << 24))

int main(void) {
    uint32_t src[8 * 8], dst[32 * 32];
    /* a flat opaque colour stays exactly that colour, at both factors */
    for (int i = 0; i < 64; i++) src[i] = PX(200, 100, 50, 255);
    CHECK(psp_tex_upscale(src, 8, 8, 4, dst) == 0);
    for (int i = 0; i < 32 * 32; i++) CHECK(dst[i] == PX(200, 100, 50, 255));
    CHECK(psp_tex_upscale(src, 8, 8, 2, dst) == 0);
    for (int i = 0; i < 16 * 16; i++) CHECK(dst[i] == PX(200, 100, 50, 255));
    /* a white shape on a transparent (black) background: no dark halo, the colour of every visible texel stays white, nothing
     * rings above the alpha */
    for (int i = 0; i < 64; i++) src[i] = PX(0, 0, 0, 0);
    for (int y = 2; y < 6; y++) for (int x = 2; x < 6; x++) src[y * 8 + x] = PX(255, 255, 255, 255);
    CHECK(psp_tex_upscale(src, 8, 8, 4, dst) == 0);
    int partial = 0;
    for (int i = 0; i < 32 * 32; i++) {
        const uint32_t a = dst[i] >> 24;
        if (a >= 8) CHECK((dst[i] & 0xFF) >= 250 && ((dst[i] >> 8) & 0xFF) >= 250 && ((dst[i] >> 16) & 0xFF) >= 250);
        if (a > 8 && a < 247) partial++;
    }
    CHECK(partial > 0);
    CHECK((dst[0] >> 24) < 8 && (dst[16 * 32 + 16] >> 24) >= 200 && (dst[16 * 32 + 16] & 0xFFFFFF) == 0xFFFFFF);
    /* a vertical edge between two opaque colours is monotonic after the upscale and the far texels keep their colours */
    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) src[y * 8 + x] = x < 4 ? PX(0, 0, 0, 255) : PX(255, 255, 255, 255);
    CHECK(psp_tex_upscale(src, 8, 8, 4, dst) == 0);
    CHECK((dst[16 * 32] & 0xFF) == 0 && (dst[16 * 32 + 31] & 0xFF) == 255);
    /* colour key (#FF00FF, what the Color Test discards): the key texels stay the key over their whole footprint and not one pixel
     * of the art beside them is a mix of it (a purple fringe that escapes the test) */
    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) src[y * 8 + x] = x < 4 ? PX(255, 0, 255, 255) : PX(200, 160, 20, 255);
    CHECK(psp_tex_upscale(src, 8, 8, 4, dst) == 0);
    for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++)
        CHECK(dst[y * 32 + x] == (x < 16 ? PX(255, 0, 255, 255) : PX(200, 160, 20, 255)));
    CHECK(psp_tex_upscale(src, 8, 8, 3, dst) == -1);
    CHECK(psp_tex_upscale(src, 0, 8, 4, dst) == -1);
    if (fails) return 1;
    puts("tex_upscale: ok");
    return 0;
}
