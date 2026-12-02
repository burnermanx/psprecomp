/* tex_compress.h -- compressed texture pack files (round 41g).
 *
 * A pack texture is `<key>.png` or, from round 41g, `<key>.estx`: a 16-byte header and the blocks the GPU samples as they
 * are, so loading one is a read and a copy (no PNG decode, a quarter of the memory of RGBA8).
 *   header  'E' 'S' 'T' 'X', u8 format, u8 0, u16 0, u32 width, u32 height (little endian)
 *   format  PSP_TEXFMT_BC7    BC7 (VK_FORMAT_BC7_UNORM_BLOCK), 4x4 blocks of 16 bytes; written here (psp_bc7_encode, mode 6)
 *           PSP_TEXFMT_ASTC4  ASTC LDR 4x4 (VK_FORMAT_ASTC_4x4_UNORM_BLOCK), 16 bytes a block; written by the Android
 *                             texture tool with ARM's astcenc (Apache-2.0)
 * Blocks run left to right, top to bottom; a size that is not a multiple of 4 gets a last row/column of blocks that
 * repeats the edge texels. Pixels in memory are uint32 with R in the low byte (the order of psp_tex_png_read). The encoder
 * is written for this project (no third-party code). */
#ifndef PSPRECOMP_TEX_COMPRESS_H
#define PSPRECOMP_TEX_COMPRESS_H

#include <stddef.h>
#include <stdint.h>

#define PSP_TEXFMT_RGBA   0
#define PSP_TEXFMT_BC7    1
#define PSP_TEXFMT_ASTC4  2

/* bytes of the blocks of a w x h texture (both compressed formats are 16 bytes per 4x4 block) */
size_t psp_estx_payload_size(int w, int h);

/* BC7 mode 6 (one subset, RGBA 7+1 bits per endpoint, 4-bit indices); out has psp_estx_payload_size(w, h) bytes */
void psp_bc7_encode(const uint32_t *rgba, int w, int h, uint8_t *out);
/* the same blocks back to w*h pixels (this decoder reads mode 6 only: it is for what psp_bc7_encode wrote) */
int psp_bc7_decode(const uint8_t *blocks, int w, int h, uint32_t *rgba);

/* .estx file I/O. read: *payload is malloc'ed (free it); -1 on any problem (bad magic, unknown format, wrong size) */
int psp_estx_write(const char *path, int format, int w, int h, const void *payload, size_t n);
int psp_estx_read(const char *path, int *format, int *w, int *h, void **payload, size_t *n);

/* `--compress-textures`: every <key>.png in dir becomes <key>.estx (BC7) and the PNG is removed once the new file is in
 * place; keys for which skip(key) returns non-zero stay as they are. `threads` encoders (0 = by the CPU count).
 * Returns how many were converted, or -1 when the directory cannot be read; *failed gets the count that failed. */
int psp_tex_compress_dir(const char *dir, int format, int threads, int (*skip)(uint64_t key), int *failed);

#endif
