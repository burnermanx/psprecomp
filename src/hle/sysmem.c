/* psprecomp — SysMemUserForUser.
 *
 * The PSP's user-memory allocator. A game asks for a block by size and
 * placement policy, gets back a UID, and turns that UID into an address with
 * sceKernelGetBlockHeadAddr. Nothing runs before this works: it is the first
 * thing almost every module does after start-up.
 *
 * Placement matters and is not a detail. A game that asks for PSP_SMEM_High
 * expects its block at the *top* of user memory, and engines rely on that to
 * keep long-lived allocations away from a low-end scratch heap. Treating every
 * request as "any free block" appears to work and then fragments in a way that
 * only shows up hours in.
 */

#include "psprecomp/hle.h"
#include "psprecomp/log.h"

#include <stdio.h>
#include <string.h>

/* Placement policies, as passed in the `type` argument. */
#define PSP_SMEM_Low          0
#define PSP_SMEM_High         1
#define PSP_SMEM_Addr         2
#define PSP_SMEM_LowAligned   3
#define PSP_SMEM_HighAligned  4

#define MAX_BLOCKS 65536
#define UID_BASE   0x00010000u

typedef struct {
    uint32_t uid;
    uint32_t addr;
    uint32_t size;
    uint32_t owner;        /* psp_sysmem_alloc_for: the pool the block belongs to (0: none) */
    uint32_t req;          /* psp_sysmem_alloc_for: the size asked for, before rounding */
    char     name[32];
    int      used;
} mem_block;

static mem_block g_block[MAX_BLOCKS];
static int       g_block_hi;
static int       g_slot_hint;      /* no free slot below this index */
/* The used blocks, by address, as three parallel arrays: placement walks start and end addresses
 * in order without touching the block table (a game that holds thousands of small blocks walks
 * thousands of them per allocation, and the 48-byte records scattered over the table made each
 * step a cache miss), and a release finds its block by binary search. Blocks never overlap. */
static uint32_t  g_oaddr[MAX_BLOCKS], g_oend[MAX_BLOCKS];
static int       g_oslot[MAX_BLOCKS];
static int       g_ord_n;
/* The free gaps of the heap, by address ([start, end), never empty): low placement is a first fit
 * over these, not over the used blocks. The game keeps thousands of small blocks packed with few
 * gaps between them, and walking the blocks was still 10% of the CPU of a song's loading on a phone. */
static uint32_t  g_hs[MAX_BLOCKS + 1], g_he[MAX_BLOCKS + 1];
static int       g_hn;
static uint32_t  g_used;           /* bytes in used blocks */
static uint32_t  g_next_uid;
static uint32_t  g_heap_lo, g_heap_hi;

/* Default user heap. Modules load at 0x08800000 and are a few megabytes, so
 * starting above them keeps the allocator from handing out memory the module
 * itself occupies. A host that knows its real layout should narrow this. */
#define DEFAULT_HEAP_LO 0x08000000u
#define DEFAULT_HEAP_HI (PSP_RAM_BASE + 0x04000000u)

void psp_sysmem_reset(void) {
    memset(g_block, 0, sizeof g_block);
    g_block_hi = 0;
    g_slot_hint = 0;
    g_ord_n = 0;
    g_used = 0;
    g_hn = 0;
    if (DEFAULT_HEAP_HI > DEFAULT_HEAP_LO) { g_hs[0] = DEFAULT_HEAP_LO; g_he[0] = DEFAULT_HEAP_HI; g_hn = 1; }
    g_next_uid = UID_BASE;
    g_heap_lo = DEFAULT_HEAP_LO;
    g_heap_hi = DEFAULT_HEAP_HI;
}

void psp_sysmem_init(void) { psp_sysmem_reset(); }

static mem_block *find_uid(uint32_t uid) {
    for (int i = 0; i < g_block_hi; i++)
        if (g_block[i].used && g_block[i].uid == uid) return &g_block[i];
    return NULL;
}

static mem_block *alloc_slot(void) {
    for (int i = g_slot_hint; i < MAX_BLOCKS; i++) {
        if (!g_block[i].used) {
            if (i + 1 > g_block_hi) g_block_hi = i + 1;
            g_slot_hint = i + 1;
            memset(&g_block[i], 0, sizeof g_block[i]);
            return &g_block[i];
        }
    }
    return NULL;
}

/* Index of the first gap that starts at or above addr. */
static int hole_lower(uint32_t addr) {
    int lo = 0, hi = g_hn;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (g_hs[mid] < addr) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static void hole_insert(int at, uint32_t b, uint32_t e) {
    memmove(&g_hs[at + 1], &g_hs[at], (size_t)(g_hn - at) * sizeof g_hs[0]);
    memmove(&g_he[at + 1], &g_he[at], (size_t)(g_hn - at) * sizeof g_he[0]);
    g_hs[at] = b;
    g_he[at] = e;
    g_hn++;
}

static void hole_erase(int at) {
    memmove(&g_hs[at], &g_hs[at + 1], (size_t)(g_hn - at - 1) * sizeof g_hs[0]);
    memmove(&g_he[at], &g_he[at + 1], (size_t)(g_hn - at - 1) * sizeof g_he[0]);
    g_hn--;
}

/* [b, e) is now used: cut it out of the gap that holds it. */
static void hole_take(uint32_t b, uint32_t e) {
    const int i = hole_lower(b + 1) - 1;           /* the last gap starting at or below b */
    if (i < 0 || g_he[i] < e || g_hs[i] > b) return;   /* not inside the heap's gaps */
    const uint32_t hs = g_hs[i], he = g_he[i];
    if (hs < b && e < he) { g_he[i] = b; hole_insert(i + 1, e, he); }
    else if (hs < b)      g_he[i] = b;
    else if (e < he)      g_hs[i] = e;
    else                  hole_erase(i);
}

/* [b, e) is free again: join it with the gaps around it. */
static void hole_give(uint32_t b, uint32_t e) {
    if (b < DEFAULT_HEAP_LO || e > DEFAULT_HEAP_HI) return;
    const int i = hole_lower(e);                   /* the first gap at or above e */
    const int left = i > 0 && g_he[i - 1] == b, right = i < g_hn && g_hs[i] == e;
    if (left && right) { g_he[i - 1] = g_he[i]; hole_erase(i); }
    else if (left)     g_he[i - 1] = e;
    else if (right)    g_hs[i] = b;
    else               hole_insert(i, b, e);
}

/* Index into the address order of the first block whose address is >= addr. */
static int ord_lower(uint32_t addr) {
    int lo = 0, hi = g_ord_n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (g_oaddr[mid] < addr) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* Call once the block's address and size are set; marks it used. */
static void ord_insert(mem_block *b) {
    int at = ord_lower(b->addr), n = g_ord_n - at;
    memmove(&g_oaddr[at + 1], &g_oaddr[at], (size_t)n * sizeof g_oaddr[0]);
    memmove(&g_oend[at + 1], &g_oend[at], (size_t)n * sizeof g_oend[0]);
    memmove(&g_oslot[at + 1], &g_oslot[at], (size_t)n * sizeof g_oslot[0]);
    g_oaddr[at] = b->addr;
    g_oend[at] = b->addr + b->size;
    g_oslot[at] = (int)(b - g_block);
    g_ord_n++;
    g_used += b->size;
    b->used = 1;
    hole_take(b->addr, b->addr + b->size);
}

/* Takes the block at address-order index `at` out and frees its slot. */
static void ord_remove_at(int at) {
    const int slot = g_oslot[at], n = g_ord_n - at - 1;
    memmove(&g_oaddr[at], &g_oaddr[at + 1], (size_t)n * sizeof g_oaddr[0]);
    memmove(&g_oend[at], &g_oend[at + 1], (size_t)n * sizeof g_oend[0]);
    memmove(&g_oslot[at], &g_oslot[at + 1], (size_t)n * sizeof g_oslot[0]);
    g_ord_n--;
    g_used -= g_block[slot].size;
    hole_give(g_block[slot].addr, g_block[slot].addr + g_block[slot].size);
    g_block[slot].used = 0;
    if (slot < g_slot_hint) g_slot_hint = slot;
}

/* The address-order index of the used block that starts at addr, or -1. */
static int ord_find(uint32_t addr) {
    const int at = ord_lower(addr);
    return at < g_ord_n && g_oaddr[at] == addr ? at : -1;
}

static void ord_remove(mem_block *b) {
    const int at = ord_find(b->addr);
    if (at >= 0) ord_remove_at(at);
}

/* Does [addr, addr+size) overlap anything already handed out? */
static int overlaps(uint32_t addr, uint32_t size) {
    const int at = ord_lower(addr);
    if (at > 0 && g_oend[at - 1] > addr) return 1;
    return at < g_ord_n && g_oaddr[at] < addr + size;
}

/* First fit walking up from the bottom of the heap: the lowest aligned address with room. One
 * pass over the blocks in address order; the address only ever moves up to the end of a block in
 * the way. */
static uint32_t place_low(uint32_t size, uint32_t align) {
    /* The same answer as walking the used blocks up from the bottom (the lowest aligned address
     * with room), found over the gaps between them. */
    for (int k = 0; k < g_hn; k++) {
        const uint64_t a = ((uint64_t)g_hs[k] + align - 1) & ~(uint64_t)(align - 1);
        if (a + size <= g_he[k]) return (uint32_t)a;
    }
    return 0;
}

/* First fit walking down from the top: the highest aligned address with room. */
static uint32_t place_high(uint32_t size, uint32_t align) {
    if (size > g_heap_hi - g_heap_lo) return 0;
    uint32_t a = (g_heap_hi - size) & ~(align - 1);
    if (a < g_heap_lo) return 0;
    for (int k = g_ord_n - 1; k >= 0; k--) {
        const uint32_t b = g_oaddr[k], e = g_oend[k];
        if (a < e && b < a + size) {
            if (b <= g_heap_lo || b < size) return 0;
            a = (b - size) & ~(align - 1);
            if (a < g_heap_lo) return 0;
        } else if (e <= a) {
            break;                                       /* every block from here on is below the gap */
        }
    }
    return a;
}

uint32_t psp_sysmem_free(void) { return (g_heap_hi - g_heap_lo) - g_used; }

static uint32_t sysmem_alloc(uint32_t size, int from_high, uint32_t owner) {
    uint32_t align = from_high ? 0x100u : 0x10u;
    uint32_t rounded = (size + align - 1) & ~(align - 1);
    if (!rounded) rounded = align;

    uint32_t addr = from_high ? place_high(rounded, align) : place_low(rounded, align);
    if (!addr) return 0;

    mem_block *b = alloc_slot();
    if (!b) return 0;
    b->uid = g_next_uid++;
    b->addr = addr;
    b->size = rounded;
    b->owner = owner;
    b->req = size;
    ord_insert(b);
    memcpy(b->name, "internal", sizeof "internal");
    /* Fresh memory reads as fresh. Games allocate a block, never initialise it,
     * and then release it; stale bytes from the previous owner look like a
     * pointer and crash them (DJMAX P3 releases an uninitialised VPL block). */
    void *p = psp_mem_ptr(addr, rounded);
    if (p) { memset(p, 0, rounded); psp_mem_note_write(addr, rounded); }
    return addr;
}

uint32_t psp_sysmem_alloc(uint32_t size, int from_high) { return sysmem_alloc(size, from_high, 0); }

void psp_sysmem_release(uint32_t addr) {
    const int at = ord_find(addr);
    if (at >= 0) ord_remove_at(at);
}

uint32_t psp_sysmem_alloc_for(uint32_t size, uint32_t owner) { return sysmem_alloc(size, 0, owner); }

uint32_t psp_sysmem_release_for(uint32_t addr, uint32_t owner) {
    const int at = ord_find(addr);
    if (at < 0 || !owner || g_block[g_oslot[at]].owner != owner) return 0;
    const uint32_t req = g_block[g_oslot[at]].req;
    ord_remove_at(at);
    return req;
}

void psp_sysmem_release_all_for(uint32_t owner) {
    if (!owner) return;
    for (int at = g_ord_n - 1; at >= 0; at--)
        if (g_block[g_oslot[at]].owner == owner) ord_remove_at(at);
}

/* ---- the calls ----------------------------------------------------------- */

static void hle_AllocPartitionMemory(void) {

    /* (partitionid, name, type, size, addr) */
    uint32_t name_ptr = psp_arg(1);
    uint32_t type     = psp_arg(2);
    uint32_t size     = psp_arg(3);
    uint32_t want     = psp_arg(4);

    /* The hardware allocator works in 256-byte granules. Rounding up matters:
     * a game that allocates 100 bytes and then writes 256 is relying on it. */
    uint32_t rounded = (size + 0xFF) & ~0xFFu;
    if (rounded == 0) rounded = 0x100;

    uint32_t align = 0x100;
    if (type == PSP_SMEM_LowAligned || type == PSP_SMEM_HighAligned) {
        align = want ? want : 0x100;
        if (align & (align - 1)) { psp_ret(SCE_KERNEL_ERROR_ILLEGAL_ATTR); return; }
        if (align < 0x100) align = 0x100;
    }

    uint32_t addr = 0;
    switch (type) {
    case PSP_SMEM_Low:
    case PSP_SMEM_LowAligned:  addr = place_low(rounded, align);  break;
    case PSP_SMEM_High:
    case PSP_SMEM_HighAligned: addr = place_high(rounded, align); break;
    case PSP_SMEM_Addr:
        if (want >= g_heap_lo && want + rounded <= g_heap_hi && !overlaps(want, rounded))
            addr = want;
        break;
    default:
        psp_ret(SCE_KERNEL_ERROR_ILLEGAL_ATTR);
        return;
    }

    if (!addr) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    mem_block *b = alloc_slot();
    if (!b) { psp_ret(SCE_KERNEL_ERROR_NO_MEMORY); return; }

    b->uid = g_next_uid++;
    b->addr = addr;
    b->size = rounded;
    psp_log("AllocPartition -> uid 0x%X at 0x%08X size %u (ends 0x%08X)\n",
            b->uid, b->addr, b->size, b->addr + b->size);
    ord_insert(b);
    psp_str(name_ptr, b->name, sizeof b->name);

    psp_ret(b->uid);
}

static void hle_FreePartitionMemory(void) {
    mem_block *b = find_uid(psp_arg(0));
    if (!b) { psp_ret(SCE_KERNEL_ERROR_UNKNOWN_UID); return; }
    ord_remove(b);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

static void hle_GetBlockHeadAddr(void) {
    mem_block *b = find_uid(psp_arg(0));
    psp_log("GetBlockHeadAddr(uid=0x%X) -> 0x%08X (size %u, ends 0x%08X)\n",
            psp_arg(0), b ? b->addr : 0, b ? b->size : 0,
            b ? b->addr + b->size : 0);
    psp_ret(b ? b->addr : 0);
}

/* Version-reporting calls. These are advisory: the firmware records the value
 * and games do not read it back, so accepting and ignoring is correct rather
 * than merely convenient. */
static void hle_SetCompiledSdkVersion(void) { psp_ret(SCE_KERNEL_ERROR_OK); }
static void hle_SetCompilerVersion(void)    { psp_ret(SCE_KERNEL_ERROR_OK); }

/* sceKernelPrintf is a game's own debug output, which makes it one of the most
 * valuable things to have working during bring-up -- it is the game telling you
 * what it thinks it is doing. Formatting is done here rather than passed to the
 * host printf because the arguments live in guest registers and, for %s, guest
 * memory. */
static void hle_Printf(void) {
    char fmt[256];
    psp_str(psp_arg(0), fmt, sizeof fmt);

    int argi = 1;
    for (const char *p = fmt; *p; p++) {
        if (*p != '%') { psp_log_putc(*p); continue; }
        p++;
        if (!*p) break;
        /* Skip flags/width/precision; we do not reproduce padding. */
        while (*p && strchr("-+ #0123456789.lhz", *p)) p++;
        switch (*p) {
        case 'd': case 'i': psp_log("%d", (int32_t)psp_arg(argi++)); break;
        case 'u':           psp_log("%u", psp_arg(argi++)); break;
        case 'x':           psp_log("%x", psp_arg(argi++)); break;
        case 'X':           psp_log("%X", psp_arg(argi++)); break;
        case 'p':           psp_log("0x%08X", psp_arg(argi++)); break;
        case 'c':           psp_log_putc((int)psp_arg(argi++)); break;
        case 's': {
            char s[256];
            psp_str(psp_arg(argi++), s, sizeof s);
            psp_log_puts(s);
            break;
        }
        case '%': psp_log_putc('%'); break;
        default:  psp_log_putc('%'); psp_log_putc(*p); break;
        }
    }
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* How much can still be handed out, and how much was ever free. A game asks
 * these to decide whether it can allocate at all, so a stubbed zero is the
 * worst possible answer: it reads as "the heap is empty" and sends the game
 * down its out-of-memory path while the memory is right there. */
static void hle_MaxFreeMemSize(void) { psp_ret(psp_sysmem_free()); }

void psp_sysmem_register(void) {
    /* NIDs are SHA-1(name)[0:4] little-endian; tests/test_hle.c verifies every
     * pair below, so a mistyped NID cannot survive. */
    psp_hle_register(0x237DBD4F, "SysMemUserForUser", "sceKernelAllocPartitionMemory", hle_AllocPartitionMemory);
    psp_hle_register(0xB6D61D02, "SysMemUserForUser", "sceKernelFreePartitionMemory",  hle_FreePartitionMemory);
    psp_hle_register(0x9D9A5BA1, "SysMemUserForUser", "sceKernelGetBlockHeadAddr",     hle_GetBlockHeadAddr);
    psp_hle_register(0x7591C7DB, "SysMemUserForUser", "sceKernelSetCompiledSdkVersion",hle_SetCompiledSdkVersion);
    psp_hle_register(0xF77D77CB, "SysMemUserForUser", "sceKernelSetCompilerVersion",   hle_SetCompilerVersion);
    psp_hle_register(0x13A5ABEF, "SysMemUserForUser", "sceKernelPrintf",               hle_Printf);
    psp_hle_register(0xA291F107, "SysMemUserForUser", "sceKernelMaxFreeMemSize",       hle_MaxFreeMemSize);
}
