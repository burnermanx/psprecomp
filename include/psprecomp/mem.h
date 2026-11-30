/* psprecomp — PSP memory map.
 *
 * The Allegrex has no TLB. Addresses are decoded by their top bits into a
 * handful of fixed regions, which makes the recompiled memory path cheap:
 * mask off the segment bits, index a flat host allocation.
 *
 *   0x00010000-0x00013FFF   scratchpad  (16 KB, fast on-chip)
 *   0x04000000-0x041FFFFF   VRAM        (2 MB)
 *   0x08000000-0x09FFFFFF   main RAM    (32 MB on PSP-2000+, 24 MB usable
 *                                        on PSP-1000 where it ends at 0x09FFFFFF
 *                                        but only 0x087FFFFF is user memory)
 *
 * Each region is mirrored at three segment bases, which differ only in cache
 * behaviour — irrelevant to us, so we fold them together:
 *   0x0.......  kernel, cached
 *   0x4.......  uncached mirror
 *   0x8.......  kernel-only, cached
 * We mask with PSP_ADDR_MASK to collapse all three onto one backing store.
 */
#ifndef PSPRECOMP_MEM_H
#define PSPRECOMP_MEM_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_ADDR_MASK       0x3FFFFFFFu  /* collapse the cache-mirror segments */

#define PSP_SCRATCH_BASE    0x00010000u
#define PSP_SCRATCH_SIZE    0x00004000u  /* 16 KB */
#define PSP_VRAM_BASE       0x04000000u
#define PSP_VRAM_SIZE       0x00200000u  /* 2 MB */
#define PSP_RAM_BASE        0x08000000u
#define PSP_RAM_SIZE        0x02000000u  /* 32 MB */

typedef struct {
    uint8_t *ram;        /* PSP_RAM_SIZE bytes */
    uint8_t *vram;       /* PSP_VRAM_SIZE bytes */
    uint8_t *scratch;    /* PSP_SCRATCH_SIZE bytes */
} psp_memory;

extern psp_memory psp_mem;

int  psp_mem_init(void);
void psp_mem_free(void);

/* Map the loaded module's image.
 *
 * A relocatable PRX links at address 0, and the recompiled C has those
 * addresses baked in as literals — `lui $v1, 0x9` becomes `0x00090000`. So the
 * module's own code and data live *outside* the console's RAM window
 * (0x08000000+) and need their own mapping at wherever the module was linked.
 * A statically linked module already sits inside RAM and needs none of this.
 *
 * Call once, before loading segments. Returns 0 on success. */
int psp_mem_map_module(uint32_t base, uint32_t size);

/* Resolve a guest address to a host pointer, or NULL if unmapped.
 * `size` is the access width; a read straddling the end of a region is
 * rejected rather than silently truncated. */
void *psp_mem_ptr(uint32_t addr, uint32_t size);

/* The PSP is little-endian and so is every host we target, so these are plain
 * loads once the address is resolved. Unmapped accesses return 0 / are dropped
 * and bump psp_mem_bad_access — a recompiled game that starts faulting here is
 * telling you the analysis missed something, so it is counted, not ignored. */
extern uint64_t psp_mem_bad_access;
void psp_mem_watch_write(uint32_t addr);
/* Print each distinct function that reads `addr` (up to 16), once. */
void psp_mem_watch_read(uint32_t addr);
int psp_mem_watch_hits(void);

/* Out-of-line accessors: every case (unmapped, VRAM, scratchpad, watches, a straddling access). */
uint8_t  psp_read8_slow (uint32_t addr);
uint16_t psp_read16_slow(uint32_t addr);
uint32_t psp_read32_slow(uint32_t addr);
float    psp_read_f32_slow(uint32_t addr);
void psp_write8_slow (uint32_t addr, uint8_t  val);
void psp_write16_slow(uint32_t addr, uint16_t val);
void psp_write32_slow(uint32_t addr, uint32_t val);
void psp_write_f32_slow(uint32_t addr, float val);

/* Fast path, inlined into the recompiled code: the module image and main RAM (where nearly every
 * guest access lands) resolve to a plain load/store. It gives exactly what the slow path gives:
 * the same region order (module first), the same bounds, and the same write tracking. Anything
 * else, or any active read/write watch (`slow`), takes the slow path. The page ids below are the
 * slow path's own (mem.c, "Write tracking"). */
typedef struct {
    uint8_t  *mod;          /* module image (NULL = none) */
    uint32_t  mod_base, mod_size;
    uint8_t  *ram;          /* psp_mem.ram */
    uint32_t  ram_size;     /* bytes of RAM the slow path maps at 0x08000000 */
    uint32_t  mod_page0;    /* page id of the module's first page */
    uint32_t  mod_pages;    /* module pages that are tracked */
    int       slow;         /* a read or write watch is set: always take the slow path */
    uint8_t  *wt_watched;   /* per page: 1 = writes are counted */
    uint32_t *wt_count;     /* per page: write counter */
} psp_mem_fast_t;
extern psp_mem_fast_t psp_mem_fast;

/* Host pointer for an access of `w` bytes, or NULL for the slow path. *page = tracking page id. */
static inline uint8_t *psp_mem_fast_ptr(uint32_t addr, uint32_t w, uint32_t *page) {
    const uint32_t a = addr & 0x3FFFFFFFu;
    uint32_t off = a - psp_mem_fast.mod_base;
    if (psp_mem_fast.mod_size && off < psp_mem_fast.mod_size) {      /* a >= base, as the slow path */
        if (off + w > psp_mem_fast.mod_size || (off >> 12) != ((off + w - 1u) >> 12)) return NULL;
        if ((off >> 12) >= psp_mem_fast.mod_pages) return NULL;
        *page = psp_mem_fast.mod_page0 + (off >> 12);
        return psp_mem_fast.mod + off;
    }
    off = a - 0x08000000u;
    if (off < psp_mem_fast.ram_size) {
        if (off + w > psp_mem_fast.ram_size || (off >> 12) != ((off + w - 1u) >> 12)) return NULL;
        *page = off >> 12;
        return psp_mem_fast.ram + off;
    }
    return NULL;
}

#define PSP_MEM_FAST_READ(TYPE, NAME)                                                   \
    static inline TYPE NAME(uint32_t addr) {                                            \
        uint32_t pg;                                                                    \
        uint8_t *p = psp_mem_fast.slow ? NULL : psp_mem_fast_ptr(addr, sizeof(TYPE), &pg); \
        if (!p) return NAME##_slow(addr);                                               \
        TYPE v; memcpy(&v, p, sizeof v); return v;                                      \
    }
#define PSP_MEM_FAST_WRITE(TYPE, NAME)                                                  \
    static inline void NAME(uint32_t addr, TYPE val) {                                  \
        uint32_t pg;                                                                    \
        uint8_t *p = psp_mem_fast.slow ? NULL : psp_mem_fast_ptr(addr, sizeof(TYPE), &pg); \
        if (!p) { NAME##_slow(addr, val); return; }                                     \
        if (psp_mem_fast.wt_watched[pg]) psp_mem_fast.wt_count[pg]++;                   \
        memcpy(p, &val, sizeof val);                                                    \
    }
PSP_MEM_FAST_READ(uint8_t,  psp_read8)
PSP_MEM_FAST_READ(uint16_t, psp_read16)
PSP_MEM_FAST_READ(uint32_t, psp_read32)
PSP_MEM_FAST_READ(float,    psp_read_f32)
PSP_MEM_FAST_WRITE(uint8_t,  psp_write8)
PSP_MEM_FAST_WRITE(uint16_t, psp_write16)
PSP_MEM_FAST_WRITE(uint32_t, psp_write32)
PSP_MEM_FAST_WRITE(float,    psp_write_f32)

/* Write tracking, for host caches derived from guest memory. psp_mem_stamp(addr, len) starts
 * counting the writes to the pages of the range and returns a stamp, or UINT64_MAX when the range
 * is not plain guest memory. The stamp of the same range is the same for as long as nothing has
 * written any byte of its pages (it can change without a write to the range itself, when another
 * part of a page was written; never the other way round). Writes by the guest are seen on their
 * own; anything that writes guest memory through a pointer from psp_mem_ptr must call
 * psp_mem_note_write. */
uint64_t psp_mem_stamp(uint32_t addr, uint32_t len);
void     psp_mem_note_write(uint32_t addr, uint32_t len);

/* Bulk copy into guest memory — used by the loader to place PRX segments. */
int psp_mem_write_block(uint32_t addr, const void *src, uint32_t len);
int psp_mem_read_block(void *dst, uint32_t addr, uint32_t len);

#ifdef __cplusplus
}
#endif

#endif /* PSPRECOMP_MEM_H */
