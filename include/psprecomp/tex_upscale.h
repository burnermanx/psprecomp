/* tex_upscale.h -- real-time upscaler for decoded RGBA8 textures (round 41, U3).
 * Pixels are uint32 with R in the low byte (the order of psp_tex_png_read). The output is src * factor in each axis, straight
 * (not premultiplied) alpha; fully transparent output texels have colour 0. */
#ifndef PSPRECOMP_TEX_UPSCALE_H
#define PSPRECOMP_TEX_UPSCALE_H

#include <stdint.h>

/* Lanczos-3, factor 2 or 4; dst has (w*factor)*(h*factor) pixels; returns 0, or -1 (bad argument, no memory) */
int psp_tex_upscale(const uint32_t *src, int w, int h, int factor, uint32_t *dst);

#endif
