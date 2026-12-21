/* psprecomp — PSP memory map. See include/psprecomp/mem.h. */

#include "psprecomp/mem.h"
#include "psprecomp/log.h"
#include "psprecomp/dispatch.h"
#include "psprecomp/cpu.h"

#undef PSP_RAM_SIZE
#define PSP_RAM_SIZE 0x04000000u /* 64 MB */

#include <stdio.h>
#include <stdlib.h>

psp_memory psp_mem;
psp_mem_fast_t psp_mem_fast;
uint64_t   psp_mem_bad_access;

/* The loaded module image, for a PRX linked outside the RAM window. */
static uint8_t *g_module;
static uint32_t g_module_base, g_module_size;

/* ---- Write tracking -------------------------------------------------------
 *
 * A host-side cache of something derived from guest memory (the Vulkan
 * renderer's texture hashes) is valid until the guest writes the bytes it was
 * derived from. Every guest store goes through psp_write8/16/32 or
 * psp_mem_write_block, so those are the funnel; the host's own writers that go
 * through psp_mem_ptr call psp_mem_note_write. psp_mem_stamp(addr, len) marks
 * the pages of a range as watched and returns the sum of their write counters:
 * the counters only grow, so the sum is the same for as long as nothing wrote
 * the range. A store costs a byte load and a branch; only pages somebody has
 * stamped count writes. Pages are numbered by their offset from psp_mem.ram
 * (RAM, VRAM and scratchpad are one allocation, RAM first, so the guest's page
 * edges are the offset's) and, after those, by their offset in the module
 * image. */
#define WT_ARENA_BYTES ((size_t)PSP_RAM_SIZE + PSP_VRAM_SIZE + PSP_SCRATCH_SIZE)
#define WT_ARENA_PAGES ((uint32_t)((WT_ARENA_BYTES + 4095u) >> 12))
#define WT_MODULE_PAGES 8192u            /* a module image beyond 32 MB is never stamped */
#define WT_PAGES (WT_ARENA_PAGES + WT_MODULE_PAGES)

static uint8_t  g_wt_watched[WT_PAGES];
static uint32_t g_wt_count[WT_PAGES];

/* Refresh the inlined fast path's copy of the map (mem.h). */
static void fast_sync(void);
static uint32_t g_wwatch;   /* defined with the watches below */
static uint32_t g_rwatch;

static void wt_reset(void) {
    memset(g_wt_watched, 0, sizeof g_wt_watched);
    memset(g_wt_count, 0, sizeof g_wt_count);
}

static void fast_sync(void) {
    psp_mem_fast_t f = {0};
    f.mod = g_module_size ? g_module : NULL;
    f.mod_base = g_module_base;
    f.mod_size = g_module_size;
    f.ram = psp_mem.ram;
    f.ram_size = psp_mem.ram ? PSP_RAM_SIZE : 0;
    f.mod_page0 = WT_ARENA_PAGES;
    f.mod_pages = WT_MODULE_PAGES;
    f.slow = g_wwatch != 0 || g_rwatch != 0;
    f.wt_watched = g_wt_watched;
    f.wt_count = g_wt_count;
    psp_mem_fast = f;
}

/* Page id of a host pointer into guest memory; UINT32_MAX = not tracked. */
static inline uint32_t wt_id(const uint8_t *p) {
    size_t off = (size_t)(p - psp_mem.ram);                 /* wraps for a pointer below the arena */
    if (off < WT_ARENA_BYTES) return (uint32_t)(off >> 12);
    if (g_module_size) {
        size_t m = (size_t)(p - g_module);
        if (m < g_module_size && (m >> 12) < WT_MODULE_PAGES) return WT_ARENA_PAGES + (uint32_t)(m >> 12);
    }
    return UINT32_MAX;
}

/* A write of `len` bytes through host pointer p. */
static inline void wt_write(const uint8_t *p, uint32_t len) {
    uint32_t a = wt_id(p);
    if (a == UINT32_MAX) return;
    uint32_t b = wt_id(p + (len ? len - 1u : 0u));
    if (b == UINT32_MAX || b < a) b = a;
    for (uint32_t i = a; i <= b; i++)
        if (g_wt_watched[i]) g_wt_count[i]++;
}

/* Bytes from `addr` to the end of the region it lies in (psp_mem_ptr's own tests); 0 = unmapped. */
static uint32_t wt_avail(uint32_t addr) {
    const uint32_t a = addr & PSP_ADDR_MASK;
    if (g_module_size && a >= g_module_base && a < g_module_base + g_module_size)
        return g_module_base + g_module_size - a;
    if (a >= PSP_RAM_BASE && a < PSP_RAM_BASE + PSP_RAM_SIZE) return PSP_RAM_BASE + PSP_RAM_SIZE - a;
    if ((a >= PSP_VRAM_BASE && a < 0x05000000u) || ((a & 0x3F000000u) == PSP_VRAM_BASE))
        return PSP_VRAM_SIZE - ((a - PSP_VRAM_BASE) & (PSP_VRAM_SIZE - 1));
    if (a >= PSP_SCRATCH_BASE && a < PSP_SCRATCH_BASE + PSP_SCRATCH_SIZE)
        return PSP_SCRATCH_BASE + PSP_SCRATCH_SIZE - a;
    return 0;
}

/* Visit the page ids of [addr, addr+len): in one piece, or, for a range that runs past the end of
 * its region (VRAM wraps: the game keeps a 512x512 texture across the end), piece by piece.
 * op 0 notes a write, op 1 stamps. Returns the stamp, or UINT64_MAX if some of it is not tracked. */
static uint64_t wt_range(uint32_t addr, uint32_t len, int op) {
    uint64_t sum = 0;
    while (len) {
        uint32_t n = wt_avail(addr);
        if (!n) return UINT64_MAX;
        if (n > len) n = len;
        const uint8_t *p = (const uint8_t *)psp_mem_ptr(addr, n);
        if (!p) return UINT64_MAX;
        uint32_t a = wt_id(p), b = wt_id(p + (n - 1u));
        if (a == UINT32_MAX || b == UINT32_MAX || b < a) return UINT64_MAX;
        if (op) { for (uint32_t i = a; i <= b; i++) { g_wt_watched[i] = 1; sum += g_wt_count[i]; } }
        else    { for (uint32_t i = a; i <= b; i++) if (g_wt_watched[i]) g_wt_count[i]++; }
        addr += n;
        len -= n;
    }
    return sum;
}

void psp_mem_note_write(uint32_t addr, uint32_t len) {
    if (len) (void)wt_range(addr, len, 0);
}

uint64_t psp_mem_stamp(uint32_t addr, uint32_t len) {
    return len ? wt_range(addr, len, 1) : UINT64_MAX;
}

/* Watch writes to one address. "Which code writes this word" is a question
 * that came up repeatedly and could only be answered by guessing; the write
 * path is the one place that can answer it directly. */
static uint32_t g_wwatch;
static int g_whits;
static int g_wlimit = 8;
static uint32_t g_wlast;
static int g_wseen;
static int g_wall;      /* EMOTIONALSENSE_WATCH_ALL=1: every write, not only a change of the value before it */
void psp_mem_watch_write(uint32_t addr) {
    g_wwatch = addr; g_whits = 0; g_wseen = 0;
    fast_sync();
    /* A field written every frame drowns in its own noise; let the caller ask
     * for more than the default handful. */
    const char *l = getenv("EMOTIONALSENSE_WATCH_LIMIT");
    if (l) g_wlimit = atoi(l);
    g_wall = getenv("EMOTIONALSENSE_WATCH_ALL") != NULL;
}
int psp_mem_watch_hits(void) { return g_whits; }

static void note_write(uint32_t addr, uint32_t width) {
    if (!g_wwatch || addr + width <= g_wwatch || addr > g_wwatch) return;
    /* Only report a change: a counter bumping once a frame is one fact, not
     * a million lines. */
    uint32_t v = psp_read32(g_wwatch);
    if (g_wseen && v == g_wlast && !g_wall) return;
    g_wlast = v; g_wseen = 1;
    if (g_whits++ < g_wlimit)
    {
        psp_log("write%u to 0x%08X (watch 0x%08X) = 0x%08X from fn 0x%08X ra 0x%08X calls",
                width * 8, addr, g_wwatch, v,
                psp_trace_last(), psp_cpu.r[PSP_REG_RA]);
        /* The return sites of the guest calls in flight, innermost first:
         * the writer is the body that called the first of them. */
        for (const psp_frame *f = psp_cpu.frame; f && f->ret; f = f->prev)
            psp_log(" 0x%08X", f->ret);
        psp_log("\n");
    }
}

/* Watch reads of one address: "which code looks at this" is the question when
 * a value is right in memory and the game still does not act on it. A field
 * read every frame would repeat one name forever, so each distinct reading
 * function is printed once. */
static uint32_t g_rwatch;
static uint32_t g_rfns[16];
static int g_rfn_n;
void psp_mem_watch_read(uint32_t addr) { g_rwatch = addr; g_rfn_n = 0; fast_sync(); }

static void note_read(uint32_t addr, uint32_t width) {
    if (!g_rwatch || addr + width <= g_rwatch || addr > g_rwatch) return;
    /* The trace of function entries is not compiled into the generated code, so
     * identify the reader by the innermost guest call in flight (the caller's
     * return site) and $ra. */
    const psp_frame *f0 = psp_cpu.frame;
    uint32_t fn = f0 && f0->ret ? f0->ret : psp_trace_last();
    for (int i = 0; i < g_rfn_n; i++) if (g_rfns[i] == fn) return;
    if (g_rfn_n < 16) {
        g_rfns[g_rfn_n++] = fn;
        psp_log("read%u of 0x%08X (watch 0x%08X) from fn 0x%08X ra 0x%08X calls",
                width * 8, addr, g_rwatch, psp_trace_last(), psp_cpu.r[PSP_REG_RA]);
        int n = 0;
        for (const psp_frame *f = f0; f && f->ret && n < 6; f = f->prev, n++)
            psp_log(" 0x%08X", f->ret);
        psp_log_putc('\n');
    }
}

/* Bad accesses were only ever counted, which says an initialiser went wrong
 * without saying which one. The addresses are what identify it, and there are
 * few enough of them (28 in the current run) to simply print. */
static void bad_access(uint32_t addr, int write, int width) {
    /* The first one matters most: everything after it may be cascade from a
     * register that was already wrong. Dump the whole file once. */
    if (psp_mem_bad_access == 0) {
        static const char *N[32] = {
            "zero","at","v0","v1","a0","a1","a2","a3","t0","t1","t2","t3",
            "t4","t5","t6","t7","s0","s1","s2","s3","s4","s5","s6","s7",
            "t8","t9","k0","k1","gp","sp","fp","ra" };
        psp_log("\n--- first bad access: %s%d at 0x%08X (last fn 0x%08X) ---\n",
                write ? "write" : "read", width * 8, addr, psp_trace_last());
        for (int i = 0; i < 32; i += 4)
            psp_log("  %-3s=0x%08X  %-3s=0x%08X  %-3s=0x%08X  %-3s=0x%08X\n",
                    N[i], psp_cpu.r[i], N[i+1], psp_cpu.r[i+1],
                    N[i+2], psp_cpu.r[i+2], N[i+3], psp_cpu.r[i+3]);
    }
    if (psp_mem_bad_access < 32)
        psp_log("psprecomp: bad %s%d at 0x%08X (last fn 0x%08X)\n",
                write ? "write" : "read", width * 8, addr, psp_trace_last());
    psp_mem_bad_access++;
}

int psp_mem_init(void) {
    /* One allocation, RAM first: a write is tracked by its offset from psp_mem.ram
     * (see "Write tracking"), and the page edges of that offset are the guest's. */
    uint8_t *arena = (uint8_t *)calloc(1, (size_t)PSP_RAM_SIZE + PSP_VRAM_SIZE + PSP_SCRATCH_SIZE);
    if (!arena) return -1;
    psp_mem.ram     = arena;
    psp_mem.vram    = arena + PSP_RAM_SIZE;
    psp_mem.scratch = arena + PSP_RAM_SIZE + PSP_VRAM_SIZE;
    psp_mem_bad_access = 0;
    wt_reset();
    fast_sync();
    return 0;
}

void psp_mem_free(void) {
    free(g_module); g_module = NULL; g_module_size = 0;
    free(psp_mem.ram);                 /* RAM, VRAM and scratchpad are one block */
    psp_mem.ram = psp_mem.vram = psp_mem.scratch = NULL;
    fast_sync();
}

/* The loaded module image, for a PRX linked outside the RAM window. */

int psp_mem_map_module(uint32_t base, uint32_t size) {
    free(g_module);
    g_module = (uint8_t *)calloc(1, size ? size : 1);
    if (!g_module) { g_module_size = 0; fast_sync(); return -1; }
    g_module_base = base;
    g_module_size = size;
    fast_sync();
    return 0;
}

void *psp_mem_ptr(uint32_t addr, uint32_t size) {
    /* Collapse the three cache-behaviour mirrors onto one backing store. */
    const uint32_t a = addr & PSP_ADDR_MASK;

    /* Checked first: a module linked at 0 would otherwise fall through every
     * region test and read as unmapped. */
    if (g_module_size && a >= g_module_base && a < g_module_base + g_module_size) {
        uint32_t off = a - g_module_base;
        if (size > g_module_size - off) return NULL;
        return g_module + off;
    }

    if (a >= PSP_RAM_BASE && a < PSP_RAM_BASE + PSP_RAM_SIZE) {
        uint32_t off = a - PSP_RAM_BASE;
        if (size > PSP_RAM_SIZE - off) return NULL;   /* straddles the end; written so a huge size cannot wrap the sum */
        return psp_mem.ram + off;
    }
    if ((a >= PSP_VRAM_BASE && a < 0x05000000u) || ((a & 0x3F000000u) == PSP_VRAM_BASE)) {
        uint32_t off = (a - PSP_VRAM_BASE) & (PSP_VRAM_SIZE - 1);
        if (size > PSP_VRAM_SIZE - off) return NULL;
        return psp_mem.vram + off;
    }
    if (a >= PSP_SCRATCH_BASE && a < PSP_SCRATCH_BASE + PSP_SCRATCH_SIZE) {
        uint32_t off = a - PSP_SCRATCH_BASE;
        if (size > PSP_SCRATCH_SIZE - off) return NULL;
        return psp_mem.scratch + off;
    }
    return NULL;
}

/* Reads of unmapped memory return 0 and are counted. Silently returning 0 is
 * what hardware roughly does, but a recompiled game should never be doing it
 * in a steady state — the counter is how you notice. */
#define READ_BODY(TYPE)                              \
    void *p = psp_mem_ptr(addr, (uint32_t)sizeof(TYPE)); \
    if (!p) { bad_access(addr, 0, (int)sizeof(TYPE)); return 0; }      \
    note_read(addr, (uint32_t)sizeof(TYPE));         \
    TYPE v;                                          \
    memcpy(&v, p, sizeof v);                         \
    return v;

uint8_t  psp_read8_slow (uint32_t addr) { READ_BODY(uint8_t)  }
uint16_t psp_read16_slow(uint32_t addr) { READ_BODY(uint16_t) }
uint32_t psp_read32_slow(uint32_t addr) { READ_BODY(uint32_t) }
float    psp_read_f32_slow(uint32_t addr) { READ_BODY(float)  }

#define WRITE_BODY(TYPE)                             \
    void *p = psp_mem_ptr(addr, (uint32_t)sizeof(TYPE)); \
    if (!p) { bad_access(addr, 1, (int)sizeof(TYPE)); return; }         \
    note_write(addr, (uint32_t)sizeof(TYPE));                    \
    wt_write((const uint8_t *)p, (uint32_t)sizeof(TYPE));        \
    memcpy(p, &val, sizeof(TYPE));

void psp_write8_slow (uint32_t addr, uint8_t  val) { WRITE_BODY(uint8_t)  }
void psp_write16_slow(uint32_t addr, uint16_t val) { WRITE_BODY(uint16_t) }
void psp_write32_slow(uint32_t addr, uint32_t val) { WRITE_BODY(uint32_t) }
void psp_write_f32_slow(uint32_t addr, float  val) { WRITE_BODY(float)    }

int psp_mem_write_block(uint32_t addr, const void *src, uint32_t len) {
    void *p = psp_mem_ptr(addr, len);
    if (!p) return -1;
    memcpy(p, src, len);
    wt_write((const uint8_t *)p, len);
    note_write(addr, len);   /* a block copy is a write too */
    return 0;
}

int psp_mem_read_block(void *dst, uint32_t addr, uint32_t len) {
    void *p = psp_mem_ptr(addr, len);
    if (!p) return -1;
    memcpy(dst, p, len);
    return 0;
}
