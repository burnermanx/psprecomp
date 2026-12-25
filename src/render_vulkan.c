/* psprecomp — Vulkan render backend.
 *
 * Implements the `psp_render_backend` interface using Vulkan 1.0+.
 *
 * All display-list interpretation, vertex format decoding, matrix transforms,
 * and per-vertex lighting stay in `src/hle/ge.c`. This backend receives
 * screen-space primitives (`psp_vertex`) and `psp_draw_state`, batches them
 * across each display list, caches decoded textures/CLUTs in `VkImage`s, and
 * executes the full GE pixel pipeline (texture combine, alpha test, depth
 * test, scissor, clear mode, and blending) on the GPU.
 */

#include "psprecomp/render.h"
#include "psprecomp/log.h"
#include "psprecomp/mem.h"
#include "psprecomp/hle.h"
#include "psprecomp/perf.h"
#include "psprecomp/hfps.h"
#include "psprecomp/tex_upscale.h"
#include "psprecomp/tex_compress.h"

#ifdef PSPRECOMP_VULKAN

#include "vk_shaders.h"
#include "vk_mini.h"
#include "vk_video_shaders.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <pthread.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#endif
#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include "vk_wsi.h"
#include "vk_track.h"

#define FB_W 480
#define FB_H 272

/* Internal resolution: the target is FB_W*N x FB_H*N and every vertex and
 * scissor is multiplied by N on the way in. Geometry is re-rasterized at that
 * size, which is the whole point; a 1x image blown up would not be. */
static int g_scale = 1;
static int g_aa = 1;                 /* supersampling factor: shown reduced by this much (psp_render_aa) */
static uint32_t *g_aa_px;            /* the reduced frame, for the copy path and captures */
static uint32_t *g_rs;               /* scratch rows of the box filter */
/* Native resolution (psp_render_native_w/h, round 42b): the target is the size of the output's picture, not a whole
 * multiple of the frame; vertices reach it through the clip space already, only the scissors and the overlay
 * rectangles need the factors (g_fx, g_fy). g_scale then is the whole number above, for the decisions that ask "above 1x?". */
static int g_vw = FB_W, g_vh = FB_H;
static float g_fx = 1.f, g_fy = 1.f;
#define VW g_vw
#define VH g_vh
/* a rectangle in frame pixels (x0, y0, w, h) to target pixels, edges rounded to the nearest */
static VkRect2D vk_scale_rect(int x, int y, int w, int h) {
    int x0 = (int)lroundf((float)x * g_fx), y0 = (int)lroundf((float)y * g_fy);
    int x1 = (int)lroundf((float)(x + w) * g_fx), y1 = (int)lroundf((float)(y + h) * g_fy);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > g_vw) x1 = g_vw;
    if (y1 > g_vh) y1 = g_vh;
    VkRect2D r = { { x0, y0 }, { (uint32_t)(x1 > x0 ? x1 - x0 : 0), (uint32_t)(y1 > y0 ? y1 - y0 : 0) } };
    return r;
}

#define MAX_VBO_VERTS     262144
#define MAX_DRAW_CMDS     16384
#define MAX_TEX_CACHE     512
#define MAX_TEX_UPLOADS   256
#define MAX_PIPELINES     128
#define TEX_STAGING_SIZE  (32u * 1024u * 1024u)

typedef struct {
    float    x, y, z;
    uint32_t rgba;
    float    u, v;
} vk_vertex;

typedef struct {
    int32_t  tex_w;
    int32_t  tex_h;
    uint32_t flags;
    uint32_t tex_env;
    uint32_t ctest_ref;  /* bits 0..23: 0x00BBGGRR ref, bits 24..25: func (0..3), bit 31: enable */
    uint32_t ctest_mask; /* bits 0..23: 0x00BBGGRR mask */
} vk_push_constants;

typedef struct {
    int               used;
    uint32_t          tex_addr;
    int               tex_bw, tex_w, tex_h, tex_fmt, tex_swizzle;
    uint32_t          clut_meta;
    uint64_t          clut_hash;
    uint64_t          data_hash;
    uint64_t          last_used;
    uint64_t          batch_used;
    uint64_t          gpu_seq;       /* the last submit (g_seq) that samples this image */

    VkImage           image;
    VkDeviceMemory    memory;
    VkImageView       view;
    VkDescriptorSet   desc_set;
    VkDescriptorSet   desc_set_linear;
    int               layout_ready;
    int               uv_scale;      /* 1, or the pack's integer multiple */
    int               gv;            /* 1 repainted by the button rules, 2 kept plain for a fill (glyph_fill), else 0: variants never take each other's slot */
    int               img_fmt;       /* PSP_TEXFMT_*: RGBA8, or the compressed blocks of a pack file */
    int               img_src;       /* 0 the game's own, else the tag of the pack entry it was made from */
    int               img_w, img_h;  /* size of the image actually allocated */
    int               img_levels;    /* mip levels of the image (1, or more for a pack texture with EMOTIONALSENSE_PACK_MIPS) */
    uint64_t          dkey;          /* the dump key of the texture (what the rules and the pack call it) */
    uint64_t          xj_cur, xj_prev;   /* the last two journals (high fps) that draw with it */
} vk_tex_entry;

typedef struct {
    int               tex_slot;
    uint32_t          staging_offset;
    int               w, h;
} vk_tex_upload;

typedef struct {
    uint64_t          key;
    VkPipeline        pipeline;
} vk_pipe_entry;

typedef struct {
    uint32_t          first_vert;
    uint32_t          vert_count;
    uint64_t          pipe_key;
    int               tex_slot;
    int               tex_filter;
    int               sc_x, sc_y, sc_w, sc_h;
    float             blend_const[4];
    vk_push_constants pc;
    int               count_pixels;
} vk_draw_cmd;

/* ---- Vulkan state -------------------------------------------------------- */

static int                     g_vk_inited = 0;
static int                     g_vk_failed = 0;

static VkInstance              g_inst;
static VkPhysicalDevice        g_phys;
static VkDevice                g_dev;
static uint32_t                g_qfam;
static VkQueue                 g_queue;
static VkCommandPool           g_cmd_pool;
static VkCommandBuffer         g_cmd;
static VkFence                 g_fence;
static VkQueryPool             g_query_pool;

/* Frames in flight (direct present only): the guest submits a batch and goes on; it waits for a slot's
 * fence only when it reuses that slot, g_nfl submits later. Slot k = seq % g_nfl owns a command buffer, a
 * fence, a query, a region of the vertex buffer and a region of the texture staging. Without direct
 * present g_nfl is 1 and every submit is retired at once (the old wait). The textures and the target
 * are shared: see vk_flush (barriers) and alloc_tex_slot (a texture is destroyed only once retired). */
#define MAX_FL 3
static int                     g_nfl = 1;
static int                     g_inflight;
static uint64_t                g_seq;            /* submits so far */
static uint64_t                g_done_seq;       /* submits known to have completed (in order) */
static VkCommandBuffer         g_fl_cmd[MAX_FL];
static VkFence                 g_fl_fence[MAX_FL];
static VkQueryPool             g_fl_query[MAX_FL];
static int                     g_fl_qused[MAX_FL];
static uint32_t                g_tex_cap = 32u * 1024u * 1024u;   /* staging bytes per slot */
static int                     g_precise_query;
static int                     g_pixel_query = 1;

/* GPU timestamps (EMOTIONALSENSE_PERF=1 only records them): where the GPU time of a frame goes. A pool per
 * submit slot (3 stamps: start, end of the texture uploads, end of the render pass), one for the publish
 * copy and one per presenter slot (vk_present_impl.h). Read with the fence already signalled, no wait bit. */
static uint32_t                g_ts_bits;        /* timestampValidBits of the queue family (0: none) */
static double                  g_ts_period;      /* nanoseconds per tick */
static VkQueryPool             g_fl_ts[MAX_FL];
static int                     g_fl_ts_used[MAX_FL];

static VkPhysicalDeviceMemoryProperties g_mem_props;

/* Render target attachments (480x272 RGBA8 color + D16_UNORM depth) */
static VkImage                 g_color_img;
static VkDeviceMemory          g_color_mem;
static VkImageView             g_color_view;

static VkImage                 g_depth_img;
static VkDeviceMemory          g_depth_mem;
static VkImageView             g_depth_view;

static VkRenderPass            g_render_pass;
static VkFramebuffer           g_framebuffer;

/* Host-visible buffers */
/* What a staging buffer holds, so an upload of the same guest region can be skipped (see
 * vk_flush step 1). Valid only while the guest has not written the region since the write-back
 * that produced it (psp_mem_stamp). Only 8888 colour: for 16-bit formats the staging keeps the
 * unquantized GPU colour, the guest keeps the packed one, and the upload re-expands the latter. */
typedef struct {
    int      valid;
    uint32_t addr, stride;
    int      x0, y0, x1, y1;
    uint64_t stamp;
} stg_state;

/* Two framebuffer staging slots at 1x. The guest double-buffers, so one slot always holds the
 * frame of the other target: the next batch on it can skip the upload when the guest has not
 * written it (stg_state, vk_flush step 1). Slot 0 is the only one at N > 1 (the scaled frame for
 * the window). */
typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    uint32_t      *ptr;
    int            coh;
    VkDeviceSize   alloc;
    stg_state      stg;
    uint64_t       used;
} fb_slot;
static fb_slot  g_fbs[2];
static int      g_fb_nslots = 1;
static uint64_t g_fb_clock;
#define g_fb_staging_buf g_fbs[0].buf
#define g_fb_staging_mem g_fbs[0].mem
#define g_fb_staging_ptr g_fbs[0].ptr
#define g_fb_coh         g_fbs[0].coh
#define g_fb_alloc       g_fbs[0].alloc

static VkBuffer                g_zb_staging_buf;
static VkDeviceMemory          g_zb_staging_mem;
static uint16_t               *g_zb_staging_ptr;

/* Staging the CPU reads back (fb, z): cached memory, maybe not coherent (then every CPU read is
 * preceded by an invalidate and every CPU write followed by a flush). */
static int                     g_zb_coh = 1, g_vbo_coh = 1, g_tex_coh = 1;
static VkDeviceSize            g_zb_alloc;
/* nonCoherentAtomSize is a power of two the spec caps at 256: ranges rounded to 256 are valid for any device. */
static const VkDeviceSize g_atom = 256;

static VkBuffer                g_vbo_buf;
static VkDeviceMemory          g_vbo_mem;
static vk_vertex              *g_vbo_ptr;
static uint32_t                g_vbo_count;

static VkBuffer                g_tex_staging_buf;
static VkDeviceMemory          g_tex_staging_mem;
static uint8_t                *g_tex_staging_ptr;
static uint32_t                g_tex_staging_off;
static vk_vertex              *g_vbo_map;        /* the whole mapping; g_vbo_ptr/g_tex_staging_ptr point into the slot being filled */
static uint8_t                *g_tex_map;
static int                     g_cur;            /* the slot the next submit uses: (g_seq + 1) % g_nfl */

/* Descriptors, shaders, and pipelines */
static VkSampler               g_sampler;
static VkSampler               g_sampler_linear;
static int                     g_hw_linear = 1;   /* EMOTIONALSENSE_VK_HW_LINEAR=0: manual bilinear at any scale */
static VkDescriptorSetLayout   g_desc_layout;
static VkDescriptorPool        g_desc_pool;
static VkPipelineLayout        g_pipe_layout;
static VkShaderModule          g_vert_mod;
static VkShaderModule          g_frag_mod;

static vk_tex_entry            g_tex_cache[MAX_TEX_CACHE];

/* ---- High fps: the journal of a frame's draws (round 42) ----------------------------------------------
 * Every vk_draw call of the frame is copied (vertices, state) and cut into units (hfps.h). At the publish the
 * journal is matched against the one before and becomes the one the presenter draws extra frames from:
 * the colour and depth the frame started from (copies kept at the publish), then every draw again with the
 * movers shifted. The textures it samples are pinned while it is the presentable one: a slot of the last two
 * journals is neither overwritten in place nor evicted (the video texture changes under the next frame). */
#define XJ_MAX_VERTS 131072
#define XJ_MAX_CMDS  4096
#define XJ_MAX_UNITS 12288
typedef struct {
    uint32_t first, count;
    VkPipeline pipe;
    uint64_t pipe_key;
    int tex_slot, tex_filter, sc_x, sc_y, sc_w, sc_h;
    float blend_const[4];
    vk_push_constants pc;
} xj_cmd;
typedef struct {
    vk_vertex *v;  uint32_t nv;
    vk_vertex *pv;                  /* effect units: the same vertices in the frame before (indexed like v) */
    int nfx;                        /* effect units (interpolated) */
    xj_cmd *c;     int nc;
    hfps_unit *u;  int nu;
    int overflow;
    uint64_t id;
    uint32_t scene;
    int nmov;
    hfps_motion mo;
    uint64_t t_pub_us;
    int64_t clk_us;                 /* dp_us() - psp_clock_us() at the publish */
    uint64_t vb;                    /* the guest vblank it was published at */
} xj_t;
static xj_t            g_xj[2];
static int             g_xj_r;             /* the journal being recorded; the other is the presentable one */
static int             g_xj_on;            /* high fps is live (direct present, resources made) */
static int             g_xj_wanted;        /* ... and the screen is faster than 60 Hz (psp_render_hfps_rate): only then is a journal kept */
static int             g_xj_hz;            /* the screen rate the presenter reported */
static uint64_t        g_xj_tpub_us;       /* when the frame the extras are drawn from was published (host monotonic) */
static int             g_dp_fifo;          /* the swapchain is FIFO: the present call itself paces the presenter */
static uint64_t        g_xj_serial;
static uint64_t        g_xj_pub_id;        /* the presentable journal's id (0: none), the pin test */
static int             g_xj_ready;         /* the presentable journal has movers or effects (read by the presenter) */
static int             g_xj_generic;       /* psp_render_high_fps == 2 */
static pthread_mutex_t g_xj_m = PTHREAD_MUTEX_INITIALIZER;   /* the journals and the base images: publish against presenter */
static psp_hfps_motion_fn g_xj_motion_fn;
static FILE           *g_xj_log;           /* EMOTIONALSENSE_HFPS_LOG: the planned units per published frame */
static inline int xj_pinned(const vk_tex_entry *e) {
    const uint64_t p = __atomic_load_n(&g_xj_pub_id, __ATOMIC_ACQUIRE);
    return p && (e->xj_cur == p || e->xj_prev == p);
}
void psp_render_set_hfps_motion(psp_hfps_motion_fn fn) { g_xj_motion_fn = fn; }
static int                     g_dummy_white_slot = -1;
static int                     g_dummy_magenta_slot = -1;

static vk_tex_upload           g_tex_uploads[MAX_TEX_UPLOADS];
static int                     g_num_tex_uploads;

static vk_pipe_entry           g_pipelines[MAX_PIPELINES];
static int                     g_num_pipelines;

static vk_draw_cmd             g_cmds[MAX_DRAW_CMDS];
static int                     g_num_cmds;

static uint64_t                g_use_tick = 1;
static uint64_t                g_batch_id = 1;

/* Active target state */
static uint32_t                g_fb_addr;
static uint32_t                g_fb_stride;
static int                     g_fb_fmt = 3;

static int                     g_batch_has_z;
static int                     g_batch_zwrite;   /* some draw of the batch writes depth: only then is it read back */
static uint32_t                g_batch_zaddr;
static int                     g_batch_zbw;

/* Region touched by the current batch. A flush only uploads and writes back
 * this much, so drawing into a target smaller than the screen cannot stomp
 * the VRAM around it. */
static int                     g_dirty_x0 = FB_W, g_dirty_y0 = FB_H;
static int                     g_dirty_x1, g_dirty_y1;

static void vk_flush(void);

/* One queue, several threads: the guest's batches and publish, the presenter's blit and present
 * (vk_present_impl.h). Everything that submits or presents holds g_q_lock; g_dp_lock keeps the
 * presenter's whole frame apart from a shutdown or a suspend. */
static pthread_mutex_t g_q_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_dp_lock = PTHREAD_MUTEX_INITIALIZER;
static int ts_on(void) { return psp_perf_on && g_ts_bits; }
static VkQueryPool ts_pool(uint32_t n) {
    VkQueryPool q = NULL;
    VkQueryPoolCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                 .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = n };
    if (!g_ts_bits || vkCreateQueryPool(g_dev, &qi, NULL, &q) != VK_SUCCESS) return NULL;
    return q;
}
static void ts_write(VkCommandBuffer cb, VkQueryPool q, uint32_t i, VkPipelineStageFlags stage) {
    vkCmdWriteTimestamp(cb, stage, q, i);
}
/* ticks between two stamps in nanoseconds (the counter wraps at timestampValidBits) */
static uint64_t ts_ns(uint64_t a, uint64_t b) {
    const uint64_t mask = g_ts_bits >= 64 ? ~0ull : ((1ull << g_ts_bits) - 1u);
    return (uint64_t)((double)((b - a) & mask) * g_ts_period);
}
static uint64_t dp_us(void);
static VkResult qsubmit(const VkSubmitInfo *si, VkFence f) {
    const uint64_t w0 = psp_perf_on ? dp_us() : 0;
    pthread_mutex_lock(&g_q_lock);
    if (w0) psp_perf_add(PSP_PERF_QLOCK_US, dp_us() - w0);
    VkResult r = vkQueueSubmit(g_queue, 1, si, f);
    pthread_mutex_unlock(&g_q_lock);
    return r;
}

/* Wait until submit `upto` (and so every earlier one: one queue) has completed, and take its pixel count. */
static void fl_retire(uint64_t upto) {
    while (g_done_seq < upto) {
        uint64_t s = g_done_seq + 1;
        int k = (int)(s % (uint64_t)g_nfl);
        struct timespec w0, w1;
        if (psp_perf_on) clock_gettime(CLOCK_MONOTONIC, &w0);
        vkWaitForFences(g_dev, 1, &g_fl_fence[k], VK_TRUE, UINT64_MAX);
        if (psp_perf_on) {
            clock_gettime(CLOCK_MONOTONIC, &w1);
            psp_perf_add(PSP_PERF_VK_WAIT_US, (uint64_t)((w1.tv_sec - w0.tv_sec) * 1000000LL + (w1.tv_nsec - w0.tv_nsec) / 1000));
        }
        if (g_fl_query[k] && g_fl_qused[k]) {
            uint64_t samples = 0;
            /* the fence is signalled, so the result is there: no wait bit */
            if (vkGetQueryPoolResults(g_dev, g_fl_query[k], 0, 1, sizeof(samples), &samples,
                                      sizeof(samples), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                psp_render_add_pixels(samples);
            g_fl_qused[k] = 0;
        }
        if (g_fl_ts[k] && g_fl_ts_used[k]) {
            uint64_t t[3];
            if (vkGetQueryPoolResults(g_dev, g_fl_ts[k], 0, 3, sizeof t, t, sizeof t[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                psp_perf_gpu(PSP_GPU_UPLOAD, ts_ns(t[0], t[1]));
                psp_perf_gpu(PSP_GPU_BATCH, ts_ns(t[1], t[2]));
            }
            g_fl_ts_used[k] = 0;
        }
        g_done_seq = s;
    }
}

static stg_state g_stg_z;
static int g_upload_skip = -1;     /* EMOTIONALSENSE_UPLOAD_SKIP=0 turns it off */
static int g_upload_check;         /* EMOTIONALSENSE_UPLOAD_CHECK=1: compare every skipped upload with guest memory */

static uint64_t stg_stamp(uint32_t addr, uint32_t stride, int bpp, int x0, int y0, int x1, int y1) {
    uint32_t start = addr + (uint32_t)(y0 * (int)stride + x0) * (uint32_t)bpp;
    uint32_t len = (uint32_t)((y1 - y0 - 1) * (int)stride + (x1 - x0)) * (uint32_t)bpp;
    return psp_mem_stamp(start, len);
}

static int stg_can_skip(const stg_state *st, uint32_t addr, uint32_t stride, int bpp,
                        int x0, int y0, int x1, int y1) {
    if (!st->valid || st->addr != addr || st->stride != stride) return 0;
    if (st->x0 != x0 || st->y0 != y0 || st->x1 != x1 || st->y1 != y1) return 0;
    uint64_t now = stg_stamp(addr, stride, bpp, x0, y0, x1, y1);
    return now != UINT64_MAX && now == st->stamp;
}

static void stg_record(stg_state *st, uint32_t addr, uint32_t stride, int bpp, int x0, int y0, int x1, int y1) {
    uint64_t sp = stg_stamp(addr, stride, bpp, x0, y0, x1, y1);
    st->valid = sp != UINT64_MAX;
    st->addr = addr; st->stride = stride;
    st->x0 = x0; st->y0 = y0; st->x1 = x1; st->y1 = y1;
    st->stamp = sp;
}

/* Debug check: the staging must equal the guest region it claims to hold. */
static void stg_verify(const char *what, const void *staging, int staging_bpp, uint32_t addr, uint32_t stride,
                       int bpp, int x0, int y0, int x1, int y1) {
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            uint32_t a = addr + (uint32_t)(y * (int)stride + x) * (uint32_t)bpp;
            uint32_t want = bpp == 4 ? psp_read32(a) : psp_read16(a);
            uint32_t got = staging_bpp == 4 ? ((const uint32_t *)staging)[y * FB_W + x]
                                            : ((const uint16_t *)staging)[y * FB_W + x];
            if (want != got) {
                psp_log("upload-check: %s staging differs from guest at (%d,%d) addr 0x%08X: guest 0x%x staging 0x%x\n",
                        what, x, y, a, want, got);
                psp_report("upload-check: %s staging differs from guest at (%d,%d) addr 0x%08X: guest 0x%x staging 0x%x\n",
                           what, x, y, a, want, got);
                return;
            }
        }
    }
}

/* ---- Memory & Buffer helpers --------------------------------------------- */

static int find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (g_mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return (int)i;
        }
    }
    return -1;
}

/* cpu_reads: the CPU reads this buffer (fb, z write-back, window). Those prefer HOST_CACHED even
 * without HOST_COHERENT: uncached/write-combined memory makes CPU reads very slow on mobile GPUs
 * (Adreno, Mali). Buffers the CPU only writes keep the old choice. EMOTIONALSENSE_STAGING_CACHED=0
 * restores the old choice everywhere. */
static int create_buffer(const char *name, VkDeviceSize size, VkBufferUsageFlags usage,
                         VkMemoryPropertyFlags props, int cpu_reads, VkBuffer *out_buf,
                         VkDeviceMemory *out_mem, void **out_ptr, int *out_coherent, VkDeviceSize *out_alloc) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(g_dev, &bci, NULL, out_buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_dev, *out_buf, &req);
    const char *e = getenv("EMOTIONALSENSE_STAGING_CACHED");
    int allow_nc = cpu_reads && !(e && e[0] == '0');
    int mt = find_mem_type(req.memoryTypeBits, props | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0 && allow_nc)
        mt = find_mem_type(req.memoryTypeBits,
                           (props & ~VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0) mt = find_mem_type(req.memoryTypeBits, props);
    if (mt < 0) return -1;
    VkMemoryPropertyFlags got = g_mem_props.memoryTypes[mt].propertyFlags;
    if (out_coherent) *out_coherent = (got & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? 1 : 0;
    /* EMOTIONALSENSE_STAGING_SYNC=1: flush/invalidate even on coherent memory (valid, only slower),
     * to exercise the non-coherent path on a machine that has none. */
    { const char *fs = getenv("EMOTIONALSENSE_STAGING_SYNC");
      if (out_coherent && cpu_reads && fs && fs[0] && fs[0] != '0') *out_coherent = 0; }
    if (out_alloc) *out_alloc = req.size;
    psp_report("vulkan: buffer %-8s %8llu bytes -> memory type %d (flags 0x%x%s%s)\n", name,
               (unsigned long long)size, mt, got,
               (got & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " cached" : " uncached",
               (got & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " coherent" : " NOT coherent");

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    if (vkAllocateMemory(g_dev, &mai, NULL, out_mem) != VK_SUCCESS) return -1;
    if (vkBindBufferMemory(g_dev, *out_buf, *out_mem, 0) != VK_SUCCESS) return -1;
    if (out_ptr) {
        if (vkMapMemory(g_dev, *out_mem, 0, size, 0, out_ptr) != VK_SUCCESS) return -1;
    }
    return 0;
}

/* Flush (CPU wrote) or invalidate (CPU is about to read) bytes [off, off+len) of a non-coherent
 * mapping, rounded out to nonCoherentAtomSize. No-op on coherent memory. */
static void sync_range(VkDeviceMemory mem, VkDeviceSize alloc, int coherent, int invalidate,
                       VkDeviceSize off, VkDeviceSize len) {
    if (coherent || len == 0) return;
    VkDeviceSize a = g_atom ? g_atom : 1;
    VkDeviceSize b = off & ~(a - 1);
    VkDeviceSize e = (off + len + a - 1) & ~(a - 1);
    VkMappedMemoryRange r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = mem,
        .offset = b,
        .size = e >= alloc ? VK_WHOLE_SIZE : e - b
    };
    if (invalidate) vkInvalidateMappedMemoryRanges(g_dev, 1, &r);
    else vkFlushMappedMemoryRanges(g_dev, 1, &r);
}

static int create_image_mips(uint32_t w, uint32_t h, uint32_t levels, VkFormat fmt,
                        VkImageUsageFlags usage, VkImageAspectFlags aspect,
                        VkImage *out_img, VkDeviceMemory *out_mem,
                        VkImageView *out_view) {
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1 },
        .mipLevels = levels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    if (vkCreateImage(g_dev, &ici, NULL, out_img) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g_dev, *out_img, &req);
    int mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) mt = find_mem_type(req.memoryTypeBits, 0);
    if (mt < 0) return -1;

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    if (vkAllocateMemory(g_dev, &mai, NULL, out_mem) != VK_SUCCESS) return -1;
    if (vkBindImageMemory(g_dev, *out_img, *out_mem, 0) != VK_SUCCESS) return -1;

    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = levels,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };
    if (vkCreateImageView(g_dev, &ivci, NULL, out_view) != VK_SUCCESS) return -1;
    return 0;
}

static int create_image(uint32_t w, uint32_t h, VkFormat fmt,
                        VkImageUsageFlags usage, VkImageAspectFlags aspect,
                        VkImage *out_img, VkDeviceMemory *out_mem,
                        VkImageView *out_view) {
    return create_image_mips(w, h, 1, fmt, usage, aspect, out_img, out_mem, out_view);
}

/* ---- Colour pack/unpack for 16-bit framebuffers -------------------------- */

#define R(c) ((c) & 0xFFu)
#define G(c) (((c) >> 8) & 0xFFu)
#define B(c) (((c) >> 16) & 0xFFu)
#define A(c) ((c) >> 24)

static uint32_t color_pack(uint32_t c, int fmt) {
    switch (fmt) {
    case 0:  return (R(c) >> 3) | ((G(c) >> 2) << 5) | ((B(c) >> 3) << 11);
    case 1:  return (R(c) >> 3) | ((G(c) >> 3) << 5) | ((B(c) >> 3) << 10) | ((A(c) >> 7) << 15);
    case 2:  return (R(c) >> 4) | ((G(c) >> 4) << 4) | ((B(c) >> 4) << 8) | ((A(c) >> 4) << 12);
    default: return c;
    }
}

/* ---- Texture hashing & caching ------------------------------------------- */

static const int TEX_BPP[11] = { 16, 16, 16, 32, 4, 8, 16, 32, 4, 8, 8 };

static uint64_t fnv1a_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

/* Hash of every byte. A sampled hash misses a partial update of a large
 * texture (a game that rewrites a few tiles of a 512x512 surface), which
 * leaves stale blocks on screen. Four independent lanes keep it fast. */
/* ---- texture decoding on helper threads -----------------------------------
 *
 * A texture in any format but linear 8888 is decoded texel by texel (psp_tex_fetch: wrap, swizzle,
 * CLUT), which made a screen's first big textures a visible part of its loading on a phone. The rows
 * of a big one are shared out to a few helper threads, each calling the same psp_tex_fetch, so the
 * result is the same texel for texel; small ones stay on the caller. psp_tex_fetch only reads (the
 * draw state, the CLUT, guest memory). EMOTIONALSENSE_TEX_THREADS=<n> sets the helpers (0 to 7,
 * default 3; 0 = all on the caller). */
#define TEXDEC_MIN_TEXELS 32768
#define TEXDEC_ROWS 8                        /* rows taken at a time */

static struct {
    pthread_mutex_t m;
    pthread_cond_t  go, done;
    int             n;                       /* helpers started */
    uint64_t        gen;                     /* job number */
    const psp_draw_state *st;
    uint32_t       *dst;
    int             w, h;
    int             next;                    /* next row to take (under m) */
    int             busy;                    /* helpers still on the job */
} g_td = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, NULL, NULL, 0, 0, 0, 0 };

/* Take rows until none are left; called with g_td.m held, returns with it held. */
static void texdec_work_locked(void) {
    const psp_draw_state *st = g_td.st;
    uint32_t *dst = g_td.dst;
    const int w = g_td.w, h = g_td.h;
    while (g_td.next < h) {
        const int y0 = g_td.next, y1 = y0 + TEXDEC_ROWS < h ? y0 + TEXDEC_ROWS : h;
        g_td.next = y1;
        pthread_mutex_unlock(&g_td.m);
        for (int y = y0; y < y1; y++)
            for (int x = 0; x < w; x++) dst[(size_t)y * (size_t)w + (size_t)x] = psp_tex_fetch(st, x, y);
        pthread_mutex_lock(&g_td.m);
    }
}

/* The helper threads (texture decode, pack loading, upscale) are joined by vk_shutdown(): a game library cannot be unloaded under them. */
static pthread_t g_aux[24];
static int g_aux_n;
static volatile int g_aux_stop;
static int aux_spawn(void *(*fn)(void *)) {
    pthread_t t;
    if (g_aux_n >= (int)(sizeof g_aux / sizeof g_aux[0]) || pthread_create(&t, NULL, fn, NULL) != 0) return -1;
    g_aux[g_aux_n++] = t;
    return 0;
}

static void *texdec_helper(void *arg) {
    (void)arg;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_td.m);
    for (;;) {
        while (g_td.gen == seen && !g_aux_stop) pthread_cond_wait(&g_td.go, &g_td.m);
        if (g_aux_stop) break;
        seen = g_td.gen;
        texdec_work_locked();
        if (--g_td.busy == 0) pthread_cond_signal(&g_td.done);
    }
    pthread_mutex_unlock(&g_td.m);
    return NULL;
}

/* Decode the w x h texture of `st` into dst (row stride w). */
static void tex_decode(const psp_draw_state *st, uint32_t *dst, int w, int h) {
    static int want = -1;
    if (want < 0) {
        const char *e = getenv("EMOTIONALSENSE_TEX_THREADS");
        want = e && *e ? atoi(e) : 3;
        if (want < 0) want = 0;
        if (want > 7) want = 7;
    }
    if (want == 0 || (int64_t)w * h < TEXDEC_MIN_TEXELS) {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) dst[(size_t)y * (size_t)w + (size_t)x] = psp_tex_fetch(st, x, y);
        return;
    }
    pthread_mutex_lock(&g_td.m);
    while (g_td.n < want) {
        if (aux_spawn(texdec_helper) != 0) break;
        g_td.n++;
    }
    g_td.st = st; g_td.dst = dst; g_td.w = w; g_td.h = h; g_td.next = 0;
    g_td.busy = g_td.n;
    g_td.gen++;
    pthread_cond_broadcast(&g_td.go);
    texdec_work_locked();                       /* the caller works too */
    while (g_td.busy > 0) pthread_cond_wait(&g_td.done, &g_td.m);
    pthread_mutex_unlock(&g_td.m);
}

static uint64_t hash_full(const uint8_t *p, size_t n) {
    const uint64_t K = 0x9E3779B97F4A7C15ull;
    uint64_t h0 = 0x243F6A8885A308D3ull, h1 = 0x13198A2E03707344ull,
             h2 = 0xA4093822299F31D0ull, h3 = 0x082EFA98EC4E6C89ull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        memcpy(w, p + i, 32);
        h0 = (h0 ^ w[0]) * K; h0 ^= h0 >> 29;
        h1 = (h1 ^ w[1]) * K; h1 ^= h1 >> 29;
        h2 = (h2 ^ w[2]) * K; h2 ^= h2 >> 29;
        h3 = (h3 ^ w[3]) * K; h3 ^= h3 >> 29;
    }
    uint64_t h = h0 ^ (h1 * 3) ^ (h2 * 5) ^ (h3 * 7);
    for (; i < n; i++) { h = (h ^ p[i]) * K; h ^= h >> 31; }
    return h ^ (uint64_t)n;
}

static uint64_t hash_texture_data_uncached(const psp_draw_state *st);

/* The hash of one texture is asked for again by every draw that uses it: about 130 per frame on
 * the gameplay screen, 25 GB of memory read in 1,700 frames, most of it the same few textures
 * (the 512x512 background video above all). The result only changes when the guest writes the
 * bytes, so it is remembered per (address, format, size, swizzle) with the write stamp of its
 * pages (mem.h, "write tracking"): an entry is exact for as long as the stamp is the one it was
 * filled with. The value is what hash_texture_data_uncached returns, so the cache
 * keys, the texture pack and the dumps cannot tell. EMOTIONALSENSE_TEX_HASH_CACHE=0 turns it
 * off; EMOTIONALSENSE_TEX_HASH_CHECK=1 hashes again on every hit and counts the stale ones. */
#define HASH_SETS 64
#define HASH_WAYS 4
#define HASH_CACHE (HASH_SETS * HASH_WAYS)
typedef struct {
    uint64_t stamp, hash;
    uint32_t addr; int fmt, bw, h, swz;
} hash_cache_entry;
static hash_cache_entry g_hash_cache[HASH_CACHE];

static uint32_t tex_total_bytes(const psp_draw_state *st) {
    if (st->tex_fmt == PSP_TPSM_DXT1 || st->tex_fmt == PSP_TPSM_DXT3 || st->tex_fmt == PSP_TPSM_DXT5) {
        uint32_t bw_blk = st->tex_bw >= 4 ? (uint32_t)st->tex_bw / 4u : 1u;
        uint32_t h_blk  = st->tex_h  >= 4 ? (uint32_t)st->tex_h  / 4u : 1u;
        return bw_blk * h_blk * (st->tex_fmt == PSP_TPSM_DXT1 ? 8u : 16u);
    }
    if (st->tex_fmt >= 0 && st->tex_fmt <= PSP_TPSM_T32) {
        uint32_t rowb = (uint32_t)st->tex_bw * (uint32_t)TEX_BPP[st->tex_fmt] / 8u;
        if (st->tex_swizzle && rowb < 16) rowb = 16;
        uint32_t rows = (uint32_t)st->tex_h;
        if (st->tex_swizzle && (rows & 7u)) rows = (rows + 7u) & ~7u;
        return rowb * rows;
    }
    return 0;
}

static uint64_t hash_texture_data(const psp_draw_state *st) {
    static int mode = -1;     /* 0 off, 1 on, 2 on and checked */
    if (mode < 0) {
        const char *e = getenv("EMOTIONALSENSE_TEX_HASH_CACHE");
        mode = (e && *e == '0') ? 0 : getenv("EMOTIONALSENSE_TEX_HASH_CHECK") ? 2 : 1;
    }
    if (!mode) return hash_texture_data_uncached(st);
    const uint32_t set = (((st->tex_addr >> 4) * 2654435761u) ^ ((uint32_t)st->tex_h * 40503u) ^
                          ((uint32_t)st->tex_bw * 9973u) ^ ((uint32_t)st->tex_fmt * 31u)) >> 7 & (HASH_SETS - 1);
    hash_cache_entry *ways = &g_hash_cache[set * HASH_WAYS];
    const uint32_t total = tex_total_bytes(st);
    const uint64_t stamp = total ? psp_mem_stamp(st->tex_addr, total) : UINT64_MAX;
    if (stamp == UINT64_MAX) return hash_texture_data_uncached(st);   /* not plain guest memory: never cached */   /* not plain guest memory: never cached */
    for (int w = 0; w < HASH_WAYS; w++) {
        hash_cache_entry *c = &ways[w];
        if (c->stamp == stamp && c->addr == st->tex_addr && c->fmt == st->tex_fmt &&
            c->bw == st->tex_bw && c->h == st->tex_h && c->swz == st->tex_swizzle) {
            if (mode == 2) {
                static unsigned long hits, stale;
                hits++;
                if (hash_texture_data_uncached(st) != c->hash) stale++;
                if (hits % 5000 == 0) psp_log("tex-hash-check: hits=%lu stale=%lu\n", hits, stale);
            }
            return c->hash;
        }
    }
    const uint64_t hv = hash_texture_data_uncached(st);
    static uint8_t victim[HASH_SETS];
    hash_cache_entry *c = &ways[victim[set]++ % HASH_WAYS];
    c->stamp = stamp; c->hash = hv; c->addr = st->tex_addr;
    c->fmt = st->tex_fmt; c->bw = st->tex_bw; c->h = st->tex_h; c->swz = st->tex_swizzle;
    return hv;
}

static uint64_t hash_texture_data_uncached(const psp_draw_state *st) {
    uint32_t total_bytes = 0;
    if (st->tex_fmt == PSP_TPSM_DXT1) {
        uint32_t bw_blk = st->tex_bw >= 4 ? (uint32_t)st->tex_bw / 4u : 1u;
        uint32_t h_blk  = st->tex_h  >= 4 ? (uint32_t)st->tex_h  / 4u : 1u;
        total_bytes = bw_blk * h_blk * 8u;
    } else if (st->tex_fmt == PSP_TPSM_DXT3 || st->tex_fmt == PSP_TPSM_DXT5) {
        uint32_t bw_blk = st->tex_bw >= 4 ? (uint32_t)st->tex_bw / 4u : 1u;
        uint32_t h_blk  = st->tex_h  >= 4 ? (uint32_t)st->tex_h  / 4u : 1u;
        total_bytes = bw_blk * h_blk * 16u;
    } else if (st->tex_fmt >= 0 && st->tex_fmt <= PSP_TPSM_T32) {
        uint32_t rowb = (uint32_t)st->tex_bw * (uint32_t)TEX_BPP[st->tex_fmt] / 8u;
        if (st->tex_swizzle && rowb < 16) rowb = 16;
        uint32_t rows = (uint32_t)st->tex_h;
        if (st->tex_swizzle && (rows & 7u)) rows = (rows + 7u) & ~7u;
        total_bytes = rowb * rows;
    }
    if (total_bytes == 0) return 0;

    const uint8_t *ptr = (const uint8_t *)psp_mem_ptr(st->tex_addr, total_bytes);
    if (!ptr) {
        /* Fallback if texture spans boundary or row wrap: hash row by row with 100% byte coverage */
        uint64_t h = 14695981039346656037ull;
        uint32_t rowb = (st->tex_fmt >= 0 && st->tex_fmt <= PSP_TPSM_T32)
                      ? (uint32_t)st->tex_bw * (uint32_t)TEX_BPP[st->tex_fmt] / 8u
                      : 0;
        if (rowb > 0) {
            for (int y = 0; y < st->tex_h; y++) {
                uint32_t raddr = st->tex_addr + (uint32_t)y * rowb;
                const uint8_t *rp = (const uint8_t *)psp_mem_ptr(raddr, rowb);
                if (rp) {
                    h ^= hash_full(rp, rowb);
                    h *= 1099511628211ull;
                } else {
                    for (uint32_t x = 0; x < rowb; x += 4) {
                        uint32_t w = psp_read32(raddr + x);
                        h ^= (uint64_t)w;
                        h *= 1099511628211ull;
                    }
                }
            }
        } else {
            for (uint32_t off = 0; off + 4 <= total_bytes; off += 4) {
                uint32_t w = psp_read32(st->tex_addr + off);
                h ^= (uint64_t)w;
                h *= 1099511628211ull;
            }
        }
        return h;
    }

    return hash_full(ptr, total_bytes);
}


/* ---- Texture dump -------------------------------------------------------
 *
 * EMOTIONALSENSE_TEX_DUMP=dir writes every texture that repeats, once, as
 * <key>.png. The key is content + CLUT + format + size and never the address:
 * the same art lands at a different address on another screen or run.
 *
 * "Repeats" is the filter that removes what is generated per frame -- text,
 * counters -- because those never come back with the same key at the same
 * address. A texture is written on its third frame, one sighting per batch.
 * Video is converted into VRAM every frame and shown for two or three
 * vblanks, so it would pass that test; addresses in VRAM are skipped.
 */

#define DUMP_SLOTS 8192
#define DUMP_ADDRS 4096

static const char *g_dump_dir;
static int         g_dump_on = -1;          /* -1 unread, 0 off, 1 on */
static FILE       *g_dump_index;
static struct { uint32_t addr; uint64_t key; uint32_t batch; uint8_t seen; }
                   g_dump_seen[DUMP_SLOTS];
static struct { uint32_t addr; uint16_t keys; } g_dump_addr[DUMP_ADDRS];
static int         g_dump_addr_n;
static int         g_dump_files;
static uint64_t    g_dump_bytes;
#define DUMP_WRITTEN 2048
static uint64_t    g_dump_written[DUMP_WRITTEN];   /* 0 = empty slot */

/* EMOTIONALSENSE_TEX_QUEUE=dir: the same capture, but only for keys that have no file in the pack
 * and none in the queue yet, so the launcher can upscale the new ones and add them to the pack. */
static int g_queue_mode;
static void pack_scan(void);
static char g_pack_dir[512];

static int file_exists(const char *dir, uint64_t key) {
    static const char *const ext[2] = { "png", "estx" };      /* a compressed pack file counts as the texture being there */
    for (int i = 0; i < 2; i++) {
        char path[640];
        snprintf(path, sizeof path, "%s/%016llx.%s", dir, (unsigned long long)key, ext[i]);
        FILE *f = fopen(path, "rb");
        if (f) { fclose(f); return 1; }
    }
    return 0;
}

static int dump_enabled(void) {
    if (g_dump_on < 0) {
        const char *d = getenv("EMOTIONALSENSE_TEX_DUMP");
        const char *q = getenv("EMOTIONALSENSE_TEX_QUEUE");
        if (!(d && *d) && q && *q) { d = q; g_queue_mode = 1; }
        g_dump_on = (d && *d) ? 1 : 0;
        if (g_dump_on) {
            g_dump_dir = d;
            if (g_queue_mode) {
                g_dump_index = NULL;
            } else {
                char path[512];
                snprintf(path, sizeof path, "%s/index.txt", d);
                g_dump_index = fopen(path, "w");
                if (!g_dump_index) {
                    psp_log("tex dump: cannot write to %s\n", d);
                    g_dump_on = 0;
                } else {
                    fprintf(g_dump_index, "# key addr fmt w h scene\n");
                }
            }
        }
    }
    return g_dump_on;
}

static uint64_t dump_key(uint64_t data, uint64_t clut, int fmt, int w, int h) {
    uint64_t k = data;
    k ^= clut + 0x9E3779B97F4A7C15ull + (k << 6) + (k >> 2);
    k ^= (uint64_t)(uint32_t)fmt * 0x100000001B3ull;
    k ^= (((uint64_t)(uint32_t)w << 32) | (uint32_t)h) * 0xC2B2AE3D27D4EB4Full;
    return k;
}

/* Counts distinct keys per address: a texture whose palette animates shows up
 * as dozens of keys on one address and must stay out of the pack. */
static void dump_addr_note(uint32_t addr) {
    for (int i = 0; i < g_dump_addr_n; i++) {
        if (g_dump_addr[i].addr == addr) {
            if (g_dump_addr[i].keys < 0xFFFFu) g_dump_addr[i].keys++;
            return;
        }
    }
    if (g_dump_addr_n < DUMP_ADDRS) {
        g_dump_addr[g_dump_addr_n].addr = addr;
        g_dump_addr[g_dump_addr_n].keys = 1;
        g_dump_addr_n++;
    }
}

static void dump_write(uint64_t key, uint32_t addr, const psp_draw_state *st,
                       int w, int h) {
    if (g_queue_mode) {
        pack_scan();
        if (file_exists(g_pack_dir, key) || file_exists(g_dump_dir, key)) return;
    }
    /* The same art turns up at several addresses (another screen, another
     * run); the key is what names the file, so write it once. */
    uint32_t wi = (uint32_t)(key >> 40) & (DUMP_WRITTEN - 1u);
    for (int probe = 0; probe < 32; probe++, wi = (wi + 1u) & (DUMP_WRITTEN - 1u)) {
        if (g_dump_written[wi] == key) return;
        if (g_dump_written[wi] == 0) { g_dump_written[wi] = key; break; }
    }

    uint32_t *px = malloc((size_t)w * (size_t)h * 4u);
    if (!px) return;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) px[(size_t)y * (size_t)w + (size_t)x] = psp_tex_fetch(st, x, y);

    char path[512];
    snprintf(path, sizeof path, "%s/%016llx.png", g_dump_dir,
             (unsigned long long)key);
    if (psp_tex_png_write(path, px, w, h) == 0) {
        g_dump_files++;
        g_dump_bytes += (uint64_t)w * (uint64_t)h * 4u;
        dump_addr_note(addr);
        if (g_dump_index)
            fprintf(g_dump_index, "%016llx %08x %d %d %d %u\n",
                    (unsigned long long)key, addr, st->tex_fmt, w, h, psp_scene_now());
    }
    free(px);
}

static void tex_dump_note(const psp_draw_state *st, uint64_t data_hash,
                          uint64_t clut_hash) {
    if (!dump_enabled()) return;
    int w = st->tex_w, h = st->tex_h;
    if (w <= 0 || h <= 0) return;
    uint64_t key = dump_key(data_hash, clut_hash, st->tex_fmt, w, h);
    uint32_t addr = st->tex_addr & PSP_ADDR_MASK;
    if (addr >= PSP_VRAM_BASE && addr < PSP_VRAM_BASE + PSP_VRAM_SIZE) {
        /* Video goes through VRAM; EMOTIONALSENSE_TEX_DUMP_VRAM=1 keeps it in
         * the dump anyway from scene 2 on, for UI art the game stages there. */
        static int vram_ok = -1;
        if (vram_ok < 0) vram_ok = getenv("EMOTIONALSENSE_TEX_DUMP_VRAM") != NULL;
        /* Scenes 0 and 1 are the opening video and the title. */
        if (!vram_ok || psp_scene_now() < 2) return;
    }

    uint32_t i = (uint32_t)((key ^ ((uint64_t)addr * 0x9E3779B97F4A7C15ull)) >> 40)
               & (DUMP_SLOTS - 1u);
    for (int probe = 0; probe < 64; probe++, i = (i + 1u) & (DUMP_SLOTS - 1u)) {
        if (g_dump_seen[i].seen == 0) {
            g_dump_seen[i].addr = addr;
            g_dump_seen[i].key = key;
            g_dump_seen[i].batch = g_batch_id;
            g_dump_seen[i].seen = 1;
            return;
        }
        if (g_dump_seen[i].addr == addr && g_dump_seen[i].key == key) {
            if (g_dump_seen[i].batch == g_batch_id) return;   /* same frame */
            g_dump_seen[i].batch = g_batch_id;
            if (g_dump_seen[i].seen < 3) {
                g_dump_seen[i].seen++;
                if (g_dump_seen[i].seen == 3) dump_write(key, addr, st, w, h);
            }
            return;
        }
    }
}

void psp_tex_dump_report(FILE *f) {
    if (!dump_enabled()) return;
    if (g_dump_index) fclose(g_dump_index);
    g_dump_index = NULL;
    int multi = 0, worst = 0;
    uint32_t worst_addr = 0;
    for (int i = 0; i < g_dump_addr_n; i++) {
        if (g_dump_addr[i].keys > 1) multi++;
        if (g_dump_addr[i].keys > worst) {
            worst = g_dump_addr[i].keys;
            worst_addr = g_dump_addr[i].addr;
        }
    }
    fprintf(f, "tex dump: %d files, %.1f MiB, %d of %d addresses carry more than "
               "one key (worst 0x%08X with %d)\n",
            g_dump_files, (double)g_dump_bytes / (1024.0 * 1024.0),
            multi, g_dump_addr_n, worst_addr, worst);
}

/* Point both sampler variants at the entry's current view. Called whenever the
 * image is (re)created, so a recycled slot never keeps a stale view. */
static int tex_desc_write(vk_tex_entry *e) {
    VkDescriptorSet *sets[2] = { &e->desc_set, &e->desc_set_linear };
    VkSampler samplers[2] = { g_sampler, g_sampler_linear };
    for (int i = 0; i < 2; i++) {
        if (!*sets[i]) {
            VkDescriptorSetAllocateInfo dsai = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = g_desc_pool,
                .descriptorSetCount = 1,
                .pSetLayouts = &g_desc_layout
            };
            if (vkAllocateDescriptorSets(g_dev, &dsai, sets[i]) != VK_SUCCESS) return -1;
        }
        VkDescriptorImageInfo dii = {
            .sampler = samplers[i],
            .imageView = e->view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkWriteDescriptorSet wds = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = *sets[i],
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &dii
        };
        vkUpdateDescriptorSets(g_dev, 1, &wds, 0, NULL);
    }
    return 0;
}

static uint64_t g_tex_gpu_now, g_tex_gpu_peak;     /* bytes of texture images alive (what the formats need, not the driver's padding) */

static uint64_t tex_img_bytes(int w, int h, int fmt, int levels) {
    uint64_t t = 0;
    for (int l = 0; l < levels; l++, w = w > 1 ? w >> 1 : 1, h = h > 1 ? h >> 1 : 1)
        t += fmt == PSP_TEXFMT_RGBA ? (uint64_t)w * (uint64_t)h * 4u : (uint64_t)psp_estx_payload_size(w, h);
    return t;
}

static VkFormat tex_vkfmt(int f) {
    return f == PSP_TEXFMT_BC7 ? VK_FORMAT_BC7_UNORM_BLOCK : f == PSP_TEXFMT_ASTC4 ? VK_FORMAT_ASTC_4x4_UNORM_BLOCK
                                                                                : VK_FORMAT_R8G8B8A8_UNORM;
}

static int alloc_tex_slot(int w, int h, int fmt, int levels) {
    int best = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 2; i < MAX_TEX_CACHE; i++) {
        if (!g_tex_cache[i].used) { best = i; break; }
        if (g_tex_cache[i].batch_used != g_batch_id && g_tex_cache[i].last_used < oldest &&
            !xj_pinned(&g_tex_cache[i])) {
            oldest = g_tex_cache[i].last_used;
            best = i;
        }
    }
    if (best < 0) {
        /* All slots used in this batch: flush and retry */
        vk_flush();
        for (int i = 2; i < MAX_TEX_CACHE; i++) {
            if (g_tex_cache[i].last_used < oldest) {
                oldest = g_tex_cache[i].last_used;
                best = i;
            }
        }
    }
    vk_tex_entry *e = &g_tex_cache[best];
    if (e->used && (e->img_w != w || e->img_h != h || e->img_fmt != fmt || e->img_levels != levels)) {
        fl_retire(e->gpu_seq);   /* a batch still in flight may sample it */
        vkDestroyImageView(g_dev, e->view, NULL);
        vkDestroyImage(g_dev, e->image, NULL);
        vkFreeMemory(g_dev, e->memory, NULL);
        e->image = VK_NULL_HANDLE;
        e->view = VK_NULL_HANDLE;
        e->memory = VK_NULL_HANDLE;
        e->used = 0;
        g_tex_gpu_now -= tex_img_bytes(e->img_w, e->img_h, e->img_fmt, e->img_levels);
    }
    if (!e->used) {
        if (create_image_mips((uint32_t)w, (uint32_t)h, (uint32_t)levels, tex_vkfmt(fmt),
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, &e->image, &e->memory, &e->view) != 0)
            return -1;
        if (tex_desc_write(e) != 0) return -1;
        e->used = 1;
        e->layout_ready = 0;
        g_tex_gpu_now += tex_img_bytes(w, h, fmt, levels);
        if (g_tex_gpu_now > g_tex_gpu_peak) g_tex_gpu_peak = g_tex_gpu_now;
    }
    e->img_w = w;
    e->img_h = h;
    e->img_fmt = fmt;
    e->img_levels = levels;
    return best;
}

static int queue_solid_texture(int slot, uint32_t color) {
    vk_tex_entry *e = &g_tex_cache[slot];
    if (!e->used) {
        if (create_image(1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, &e->image, &e->memory, &e->view) != 0)
            return -1;
        if (tex_desc_write(e) != 0) return -1;
        e->used = 1;
        e->tex_w = 1;
        e->tex_h = 1;
        e->img_w = 1;
        e->img_h = 1;
        e->img_fmt = PSP_TEXFMT_RGBA;
        e->img_levels = 1;
        e->layout_ready = 0;
    }
    uint32_t off = (g_tex_staging_off + 3u) & ~3u;
    *(uint32_t *)(g_tex_staging_ptr + off) = color;
    g_tex_staging_off = off + 4u;
    g_tex_uploads[g_num_tex_uploads++] = (vk_tex_upload){ slot, off, 1, 1 };
    e->batch_used = g_batch_id;
    return slot;
}

/* ---- Texture pack --------------------------------------------------------
 *
 * <data>/textures/<key>.png replaces a texture at upload time. The key is the
 * one the dump writes, so a pack is the dump directory with the files
 * upscaled: no index, no manifest, and a file that is not there simply means
 * "keep the original".
 *
 * The replacement must be an integer multiple of the original, because the
 * UVs stay in original texels. The scale is applied where the vertices are
 * emitted and the shader sees the scaled size, so wrapping and clamping keep
 * working in the scaled space.
 *
 * Round 41g: the pack no longer holds the first frame back. Helper threads (at a low priority) read the files while the
 * game already runs on the original textures, and a texture changes to its pack version the first time a batch asks
 * for it after the file is ready (the cache entry of the original is not a hit once the pack version exists). The
 * render thread never waits: a lookup of a texture that is not ready yet answers "keep the original" and moves the
 * file to the front of the queue. Decoding on first use, on the render thread, was the thing that underran the audio
 * (measured at vblank 2067), and that is still never done. During a song (scene 3) a texture that became ready in
 * that same scene is held back until the next one, so nothing changes under the player's eyes in the middle of it.
 *
 * Files: <key>.estx (BC7 or ASTC 4x4 blocks, uploaded as they are: no decode, a quarter of the memory) or <key>.png (a
 * pack of an earlier version, decoded here). A key with both uses the .estx. A compressed file the GPU cannot sample
 * (BC7 on a phone, ASTC on most desktops) is skipped, with a line in the log, and so is a compressed file for a texture
 * the button rules repaint (the converter leaves those as PNG). EMOTIONALSENSE_PACK_THREADS=<n> (default 3, 1 to 8) and
 * EMOTIONALSENSE_PACK_SYNC=1 (wait for the whole pack before the first frame, the old behaviour) are for measuring. */

#define PACK_MAX 1024
#define PACK_TAG_PACK 1
#define PACK_TAG_UP 2

typedef struct {
    uint64_t  key;
    uint32_t *px;           /* RGBA8 texels, or the blocks of a compressed file */
    int       w, h;
    int       fmt;          /* PSP_TEXFMT_* */
    int       tag;          /* PACK_TAG_*: what made it (a cache entry made from another source is not a hit) */
    uint32_t  ready_gen;    /* the scene generation it became ready in */
    uint64_t  bytes;        /* what an upload copies (all the levels) */
    int       levels;       /* mip levels in px, 1 unless EMOTIONALSENSE_PACK_MIPS */
    int       state;        /* 0 empty, 1 loaded (atomic: set last, read with acquire) */
} vk_pack_entry;

typedef struct { uint64_t key; int estx; int state; int wanted; } vk_pack_job;   /* state 0 waiting, 1 taken, 2 done */

static vk_pack_entry g_pack[PACK_MAX];
static vk_pack_job   g_pj[PACK_MAX];
/* Files that appear while the game runs (the launcher's upscaler, round 56). g_pj is sorted and read without the lock by
 * pack_want, so it is never touched after the first scan; the new names go to this second, small list instead. Only the
 * render thread appends (key and estx first, then g_pa_n with a release store), workers read it under g_pack_m, and
 * pack_want reads the first g_pa_n entries with an acquire load: no sorting, no moving, no race. */
#define PACK_ADD_MAX 512
static vk_pack_job   g_pa[PACK_ADD_MAX];
static int           g_pa_n;
static int           g_pack_ready_logged, g_pack_added_total;
static struct { long long mtime_ns; long long size; } g_pack_mark;
static int           g_pj_n, g_pj_pending, g_pj_threads, g_pack_want_threads = 3;
static pthread_mutex_t g_pack_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pack_cv = PTHREAD_COND_INITIALIZER;
static int           g_pack_scanned;
static int           g_pack_held;                     /* lookups answered "not yet" for a texture ready inside a song */
static int           g_pack_used, g_pack_estx, g_pack_skipped, g_pack_unsupported, g_pack_glyph_skipped, g_pack_over;
static uint64_t      g_pack_bytes, g_pack_limit;
static uint64_t      g_pack_t0, g_pack_ready_ns, g_pack_cpu_ns;
static float         g_uv_scale = 1.0f;
static int           g_gpu_bc7, g_gpu_astc;           /* the device can sample these (set where the device is made) */
static uint32_t      g_scene_gen;                     /* counts scene changes, as seen by the render thread */
static uint32_t      g_scene_last = 0xFFFFFFFFu;

static uint64_t pack_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static uint32_t pack_slot(uint64_t key) {
    return (uint32_t)(key >> 40) & (PACK_MAX - 1u);
}

/* Insert one loaded file (g_pack_m held). Returns 0 when it fits, -1 when it does not. */
static int pack_insert(uint64_t key, uint32_t *px, int w, int h, int fmt, uint64_t bytes, int levels) {
    uint32_t i = pack_slot(key);
    for (int probe = 0; probe < 64; probe++, i = (i + 1u) & (PACK_MAX - 1u)) {
        vk_pack_entry *e = &g_pack[i];
        if (e->state == 0) {
            e->key = key; e->px = px; e->w = w; e->h = h; e->fmt = fmt; e->tag = PACK_TAG_PACK; e->bytes = bytes; e->levels = levels;
            e->ready_gen = __atomic_load_n(&g_scene_gen, __ATOMIC_RELAXED);
            g_pack_used++;
            if (fmt != PSP_TEXFMT_RGBA) g_pack_estx++;
            g_pack_bytes += bytes;
            __atomic_store_n(&e->state, 1, __ATOMIC_RELEASE);
            return 0;
        }
        if (e->key == key) return 0;    /* same art twice; keep the first */
    }
    return -1;
}

/* EMOTIONALSENSE_PACK_MIPS=1 (off by default, so a pack is sampled exactly as before): a pack texture gets a full mip chain,
 * made here on the loader thread, and the shader samples it with the hardware (F_MIPS) so a 4x texture drawn at 1x or 2x is
 * averaged down instead of read one texel in 16. RGBA8 files: box filter. BC7 files: decoded (mode 6, what the converter
 * writes), box filtered and encoded again per level; the file on disk stays as it is, so an older .estx keeps working.
 * shortcut: ASTC files get no levels (no decoder here), when the Android pack needs them write them in the .estx. */
#define PACK_MIP_MAX 14
static int pack_mips_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("EMOTIONALSENSE_PACK_MIPS"); on = e && *e && strcmp(e, "0") != 0; }
    return on;
}

static void pack_make_mips(uint32_t **pxp, int w, int h, int fmt, uint64_t *bytes, int *levels) {
    if (fmt == PSP_TEXFMT_ASTC4 || w < 2 || h < 2) return;
    int n = 1;
    for (int m = w > h ? w : h; m > 1 && n < PACK_MIP_MAX; m >>= 1) n++;
    uint64_t total = 0;
    for (int l = 0, lw = w, lh = h; l < n; l++, lw = lw > 1 ? lw >> 1 : 1, lh = lh > 1 ? lh >> 1 : 1)
        total += fmt == PSP_TEXFMT_RGBA ? (uint64_t)lw * (uint64_t)lh * 4u : psp_estx_payload_size(lw, lh);
    uint8_t *out = malloc((size_t)total);
    uint32_t *cur = malloc((size_t)w * (size_t)h * 4u);
    if (!out || !cur) { free(out); free(cur); return; }
    if (fmt == PSP_TEXFMT_RGBA) memcpy(cur, *pxp, (size_t)w * (size_t)h * 4u);
    else if (psp_bc7_decode((const uint8_t *)*pxp, w, h, cur) != 0) { free(out); free(cur); return; }
    memcpy(out, *pxp, fmt == PSP_TEXFMT_RGBA ? (size_t)w * (size_t)h * 4u : psp_estx_payload_size(w, h));   /* level 0 as loaded */
    size_t off = fmt == PSP_TEXFMT_RGBA ? (size_t)w * (size_t)h * 4u : psp_estx_payload_size(w, h);
    int cw = w, ch = h;
    for (int l = 1; l < n; l++) {
        const int nw = cw > 1 ? cw >> 1 : 1, nh = ch > 1 ? ch >> 1 : 1;
        uint32_t *nx = malloc((size_t)nw * (size_t)nh * 4u);
        if (!nx) { free(out); free(cur); return; }
        for (int y = 0; y < nh; y++)
            for (int x = 0; x < nw; x++) {
                const int x0 = x * 2, x1 = x0 + 1 < cw ? x0 + 1 : x0, y0 = y * 2, y1 = y0 + 1 < ch ? y0 + 1 : y0;
                const uint32_t q[4] = { cur[y0 * cw + x0], cur[y0 * cw + x1], cur[y1 * cw + x0], cur[y1 * cw + x1] };
                uint32_t v = 0;
                for (int c = 0; c < 32; c += 8)
                    v |= (((q[0] >> c & 255u) + (q[1] >> c & 255u) + (q[2] >> c & 255u) + (q[3] >> c & 255u) + 2u) >> 2) << c;
                nx[y * nw + x] = v;
            }
        free(cur);
        cur = nx; cw = nw; ch = nh;
        if (fmt == PSP_TEXFMT_RGBA) { memcpy(out + off, cur, (size_t)cw * (size_t)ch * 4u); off += (size_t)cw * (size_t)ch * 4u; }
        else { psp_bc7_encode(cur, cw, ch, out + off); off += psp_estx_payload_size(cw, ch); }
    }
    free(cur);
    free(*pxp);
    *pxp = (uint32_t *)out;
    *bytes = total;
    *levels = n;
}

/* Load one file of the pack on a helper thread. */
static void pack_load_job(const vk_pack_job *j) {
    char path[640];
    snprintf(path, sizeof path, "%s/%016llx.%s", g_pack_dir, (unsigned long long)j->key, j->estx ? "estx" : "png");
    uint32_t *px = NULL;
    int w = 0, h = 0, fmt = PSP_TEXFMT_RGBA;
    uint64_t bytes = 0;
    if (j->estx) {
        void *blocks = NULL;
        size_t n = 0;
        if (psp_estx_read(path, &fmt, &w, &h, &blocks, &n) != 0) return;
        const int ok = fmt == PSP_TEXFMT_BC7 ? g_gpu_bc7 : fmt == PSP_TEXFMT_ASTC4 ? g_gpu_astc : 0;
        if (!ok) {
            free(blocks);
            pthread_mutex_lock(&g_pack_m);
            if (!g_pack_unsupported++)
                psp_log("tex pack: %s files are not usable on this GPU, keeping the original textures for them "
                        "(make the pack again for this device)\n", fmt == PSP_TEXFMT_BC7 ? "BC7" : "ASTC");
            pthread_mutex_unlock(&g_pack_m);
            return;
        }
        px = blocks;
        bytes = n;
    } else {
        if (psp_tex_png_read(path, &px, &w, &h) != 0) return;
        bytes = (uint64_t)w * (uint64_t)h * 4u;
    }
    int levels = 1;
    if (pack_mips_on()) pack_make_mips(&px, w, h, fmt, &bytes, &levels);
    pthread_mutex_lock(&g_pack_m);
    if (g_pack_bytes + bytes > g_pack_limit) {
        free(px);
        if (!g_pack_over) {
            g_pack_over = 1;
            psp_log("tex pack: over the %llu MiB budget, keeping the original textures\n",
                    (unsigned long long)(g_pack_limit >> 20));
        }
    } else if (pack_insert(j->key, px, w, h, fmt, bytes, levels) != 0) free(px);
    pthread_mutex_unlock(&g_pack_m);
}

static void *pack_worker(void *arg) {
    (void)arg;
#ifdef __linux__
    /* the game's own threads (guest CPU, GE, audio) come first: this is background work */
    (void)setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10);
#endif
    for (;;) {
        if (g_aux_stop) return NULL;
        pthread_mutex_lock(&g_pack_m);
        int j = -1;
        const int total = g_pj_n + g_pa_n;
#define PJ(i) ((i) < g_pj_n ? &g_pj[i] : &g_pa[(i) - g_pj_n])
        for (int i = 0; i < total && j < 0; i++)
            if (PJ(i)->state == 0 && __atomic_load_n(&PJ(i)->wanted, __ATOMIC_RELAXED)) j = i;   /* asked for already */
        for (int i = 0; i < total && j < 0; i++)
            if (PJ(i)->state == 0) j = i;
        if (j < 0) { pthread_mutex_unlock(&g_pack_m); return NULL; }
        PJ(j)->state = 1;
        const vk_pack_job job = *PJ(j);
        pthread_mutex_unlock(&g_pack_m);
        static int delay_ms = -1;                   /* EMOTIONALSENSE_PACK_DELAY_MS: a slow disk, to test the swap hold */
        if (delay_ms < 0) { const char *d = getenv("EMOTIONALSENSE_PACK_DELAY_MS"); delay_ms = d && *d ? atoi(d) : 0; }
        if (delay_ms > 0) { struct timespec ts = { delay_ms / 1000, (long)(delay_ms % 1000) * 1000000L }; nanosleep(&ts, NULL); }
        const uint64_t t0 = pack_now_ns();
        pack_load_job(&job);
        const uint64_t dt = pack_now_ns() - t0;
        pthread_mutex_lock(&g_pack_m);
        PJ(j)->state = 2;
#undef PJ
        g_pack_cpu_ns += dt;
        if (--g_pj_pending == 0) {
            if (!g_pack_ready_logged) {
            g_pack_ready_logged = 1;
            g_pack_ready_ns = pack_now_ns() - g_pack_t0;
            psp_log("tex pack: ready after %.2f s on %d threads: %d textures, %.1f MiB in memory (%d compressed), %d skipped, "
                    "%.2f s of CPU\n", (double)g_pack_ready_ns / 1e9, g_pj_threads, g_pack_used,
                    (double)g_pack_bytes / (1024.0 * 1024.0), g_pack_estx, g_pack_unsupported + g_pack_glyph_skipped,
                    (double)g_pack_cpu_ns / 1e9);
            }
            pthread_cond_broadcast(&g_pack_cv);
        }
        pthread_mutex_unlock(&g_pack_m);
    }
}

static int pack_job_cmp(const void *a, const void *b) {
    const vk_pack_job *x = a, *y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return y->estx - x->estx;                       /* .estx first, so a key with both keeps it */
}

static int pack_name_key(const char *name, uint64_t *key, int *estx) {
    const size_t n = strlen(name);
    if (n != 20 && n != 21) return 0;
    if (strcmp(name + 16, ".png") == 0) *estx = 0;
    else if (strcmp(name + 16, ".estx") == 0) *estx = 1;
    else return 0;
    uint64_t k = 0;
    for (int i = 0; i < 16; i++) {
        int c = name[i], v;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else return 0;
        k = (k << 4) | (uint64_t)v;
    }
    *key = k;
    return 1;
}

static void pack_add_name(const char *name) {
    uint64_t key;
    int estx;
    if (g_pj_n < PACK_MAX && pack_name_key(name, &key, &estx)) g_pj[g_pj_n++] = (vk_pack_job){ key, estx, 0, 0 };
}

static void pack_list(void (*cb)(const char *)) {
#ifdef _WIN32
    char pattern[640];
    snprintf(pattern, sizeof pattern, "%s\\*", g_pack_dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) cb(fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(g_pack_dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) cb(de->d_name);
    closedir(d);
#endif
}

/* <pack>/.added: the launcher's upscaler rewrites it after it adds files; a change in size or mtime is the signal. */
static int pack_mark_read(void) {
    char path[640];
    snprintf(path, sizeof path, "%s/.added", g_pack_dir);
    struct stat sb;
    long long m = 0, z = 0;
    if (stat(path, &sb) == 0) {
#ifdef _WIN32
        m = (long long)sb.st_mtime * 1000000000ll;
#else
        m = (long long)sb.st_mtim.tv_sec * 1000000000ll + sb.st_mtim.tv_nsec;
#endif
        z = (long long)sb.st_size;
    }
    const int changed = m != g_pack_mark.mtime_ns || z != g_pack_mark.size;
    g_pack_mark.mtime_ns = m; g_pack_mark.size = z;
    return changed;
}

static void pack_start_threads(int want) {
    for (int i = 0; i < want; i++) {
        if (aux_spawn(pack_worker) == 0) g_pj_threads++;
    }
}

static void pack_added_name(const char *name) {
    uint64_t key;
    int estx;
    if (!pack_name_key(name, &key, &estx)) return;
    int lo = 0, hi = g_pj_n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (g_pj[mid].key == key) return;
        if (g_pj[mid].key < key) lo = mid + 1; else hi = mid - 1;
    }
    for (int i = 0; i < g_pa_n; i++) {
        if (g_pa[i].key == key) return;             /* a .png and an .estx of one key: the first seen stays */
    }
    if (g_pj_n + g_pa_n >= PACK_MAX || g_pa_n >= PACK_ADD_MAX) return;
    pthread_mutex_lock(&g_pack_m);
    g_pa[g_pa_n] = (vk_pack_job){ key, estx, 0, 0 };
    g_pj_pending++;
    __atomic_store_n(&g_pa_n, g_pa_n + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_pack_m);
}

/* On a scene change that is not a song: if the marker changed, take the names that are new and load them with the
 * same workers and the same memory budget. A texture already on the GPU with the original art switches to the pack's
 * the next time it is looked up (the cache entry made from another source is not a hit), which is the next frame
 * that uses it, and a song holds that back until the next scene (pack_lookup). */
static void pack_check_added(void) {
    if (!g_pack_scanned || !g_pack_dir[0] || !pack_mark_read()) return;
    const int before = g_pa_n;
    pack_list(pack_added_name);
    const int n = g_pa_n - before;
    if (n <= 0) return;
    g_pack_added_total += n;
    if (!g_pack_t0) g_pack_t0 = pack_now_ns();
    psp_log("tex pack: +%d new files\n", n);
    pack_start_threads(n < g_pack_want_threads ? n : g_pack_want_threads);
}

static void pack_scan(void) {
    if (g_pack_scanned) return;
    g_pack_scanned = 1;

    const char *env = getenv("EMOTIONALSENSE_TEX_PACK");
    if (env && *env) {
        snprintf(g_pack_dir, sizeof g_pack_dir, "%s", env);
    } else {
        snprintf(g_pack_dir, sizeof g_pack_dir, "%s/textures", psp_io_root());
    }
    /* A 4x pack of the whole game is a few hundred MiB decoded; the budget is
     * there so a bigger pack degrades to the original art instead of failing
     * an allocation somewhere deep in the driver. */
    const char *max = getenv("EMOTIONALSENSE_TEX_PACK_MAX");
    uint64_t mib = max && *max ? strtoull(max, NULL, 10) : 1024u;
    g_pack_limit = mib * 1024u * 1024u;

    pack_list(pack_add_name);
    pack_mark_read();
    if (g_pj_n == 0) return;
    qsort(g_pj, (size_t)g_pj_n, sizeof g_pj[0], pack_job_cmp);
    int k = 0;                                      /* one job per key */
    for (int i = 0; i < g_pj_n; i++)
        if (i == 0 || g_pj[i].key != g_pj[k - 1].key) g_pj[k++] = g_pj[i];
    g_pj_n = k;
    g_pj_pending = k;

    int want = 3;
    const char *te = getenv("EMOTIONALSENSE_PACK_THREADS");
    if (te && *te) want = atoi(te);
    if (want < 1) want = 1;
    if (want > 8) want = 8;
    const int sync = getenv("EMOTIONALSENSE_PACK_SYNC") && getenv("EMOTIONALSENSE_PACK_SYNC")[0] == '1';
    g_pack_t0 = pack_now_ns();
    g_pack_want_threads = want;
    pack_start_threads(want);
    if (g_pj_threads == 0) pack_worker(NULL);       /* no thread could start: load here, before the first frame */
    psp_log("tex pack: %d files, loading on %d threads%s\n", k, g_pj_threads, sync ? " (waiting for all of them)" : " in the background");
    if (sync) {
        pthread_mutex_lock(&g_pack_m);
        while (g_pj_pending > 0) pthread_cond_wait(&g_pack_cv, &g_pack_m);
        pthread_mutex_unlock(&g_pack_m);
    }
}

/* The game asked for a texture that is in the pack and not loaded yet: take its file next. */
static void pack_want(uint64_t key) {
    int lo = 0, hi = g_pj_n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (g_pj[mid].key == key) { __atomic_store_n(&g_pj[mid].wanted, 1, __ATOMIC_RELAXED); return; }
        if (g_pj[mid].key < key) lo = mid + 1; else hi = mid - 1;
    }
    const int na = __atomic_load_n(&g_pa_n, __ATOMIC_ACQUIRE);
    for (int i = 0; i < na; i++)
        if (g_pa[i].key == key) { __atomic_store_n(&g_pa[i].wanted, 1, __ATOMIC_RELAXED); return; }
}

static vk_pack_entry *pack_lookup(uint64_t key, int w, int h) {
    uint32_t i = pack_slot(key);
    for (int probe = 0; probe < 64; probe++, i = (i + 1u) & (PACK_MAX - 1u)) {
        vk_pack_entry *e = &g_pack[i];
        if (__atomic_load_n(&e->state, __ATOMIC_ACQUIRE) == 0) break;
        if (e->key != key) continue;
        if (w <= 0 || h <= 0 || e->w < w || e->h < h ||
            e->w % w || e->h % h || e->w / w != e->h / h) {
            g_pack_skipped++;
            return NULL;
        }
        /* ready in this very scene and the scene is a song: the swap waits for the next scene */
        if (g_scene_last == 3 && e->ready_gen == __atomic_load_n(&g_scene_gen, __ATOMIC_RELAXED)) { g_pack_held++; return NULL; }
        return e;
    }
    if (__atomic_load_n(&g_pj_pending, __ATOMIC_RELAXED) > 0) pack_want(key);
    return NULL;
}

void psp_tex_pack_report(FILE *f) {
    if (!f || (g_pack_used == 0 && g_pack_skipped == 0 && g_pj_n == 0)) return;
    pthread_mutex_lock(&g_pack_m);
    fprintf(f, "tex pack: %d textures (%d compressed), %.1f MiB in memory, %d skipped (%d the GPU cannot sample, %d repainted by the "
               "button rules), %d never matched a size, %d lookups held back during a song; %s\n",
            g_pack_used, g_pack_estx, (double)g_pack_bytes / (1024.0 * 1024.0), g_pack_unsupported + g_pack_glyph_skipped,
            g_pack_unsupported, g_pack_glyph_skipped, g_pack_skipped, g_pack_held,
            g_pj_pending ? "still loading at exit" : "loading finished");
    if (g_pack_added_total) fprintf(f, "tex pack: %d files added while the game ran\n", g_pack_added_total);
    if (!g_pj_pending && g_pack_t0)
        fprintf(f, "tex pack: loaded in %.2f s on %d threads (%.2f s of CPU), in the background of the game\n",
                (double)g_pack_ready_ns / 1e9, g_pj_threads, (double)g_pack_cpu_ns / 1e9);
    pthread_mutex_unlock(&g_pack_m);
    fprintf(f, "tex images: %.1f MiB alive at exit, %.1f MiB at the peak (the formats' sizes; the driver pads)\n",
            (double)g_tex_gpu_now / (1024.0 * 1024.0), (double)g_tex_gpu_peak / (1024.0 * 1024.0));
}

/* ---- Button glyphs -------------------------------------------------------
 *
 * See psp_glyph_rule / psp_glyph_map. The rewrite happens on the uploaded copy, at whatever
 * integer scale a pack gave the texture, and the cache entry carries the map's id in its hash
 * so the original and every rewritten version never collide. */

#define GLYPH_SALT 0x5A17C0DE5A17C0DEull
static const psp_glyph_rule *g_glyph_rules;
static int g_glyph_n;
static psp_glyph_map g_gmap[2];            /* double buffer: the host writes one, the uploads read the other */
static volatile int g_gmap_cur;

void psp_render_set_glyph_rules(const psp_glyph_rule *rules, int n) {
    g_glyph_rules = rules;
    g_glyph_n = n;
}

void psp_render_set_glyph_map(const psp_glyph_map *m) {
    const int nxt = g_gmap_cur ^ 1;
    if (m) g_gmap[nxt] = *m; else memset(&g_gmap[nxt], 0, sizeof g_gmap[nxt]);
    __sync_synchronize();
    g_gmap_cur = nxt;
}

int psp_render_glyph_key(uint64_t key) {
    for (int i = 0; i < g_glyph_n; i++)
        if (g_glyph_rules[i].key == key) return 1;
    return 0;
}

static const psp_tex_patch *g_tex_patches;
static int g_tex_patch_n;
static int g_draw_trace_on;      /* EMOTIONALSENSE_DRAW_TRACE=x0,y0,x1,y1: log the textured draws that touch that rectangle */
static int g_draw_trace[4];
static void draw_trace_init(void) {
    const char *e = getenv("EMOTIONALSENSE_DRAW_TRACE");
    if (e && sscanf(e, "%d,%d,%d,%d", &g_draw_trace[0], &g_draw_trace[1], &g_draw_trace[2], &g_draw_trace[3]) == 4) g_draw_trace_on = 1;
}
/* ---- Hidden draws (psp_hide_rule): the host draws a widget of its own over one of the game's ---- */
static const psp_hide_rule *g_hide;
static int g_hide_n;
static int (*g_hide_paint)(int rule, const int *box, psp_hide_image *img);
static uint8_t g_hide_drawn[8];     /* the frame already has that rule's image */
void psp_render_set_hide_rules(const psp_hide_rule *r, int n) { g_hide = r; g_hide_n = n > 8 ? 8 : n; }
void psp_render_set_hide_paint(int (*paint)(int rule, const int *box, psp_hide_image *img)) { g_hide_paint = paint; }

void psp_render_set_tex_patches(const psp_tex_patch *p, int n) { g_tex_patches = p; g_tex_patch_n = n; }

static int glyph_has_rule(uint64_t key, int w, int h) {
    for (int i = 0; i < g_glyph_n; i++)
        if (g_glyph_rules[i].key == key && g_glyph_rules[i].w == w && g_glyph_rules[i].h == h)
            return 1;
    return 0;
}

static int glyph_sym_index(char c) {
    return c == 'x' ? 0 : c == 'o' ? 1 : c == 's' ? 2 : c == 't' ? 3 : c == 'S' ? 4 : c == 'E' ? 5 : c == 'l' ? 6 : c == 'r' ? 7 : -1;
}

static int px_lum(uint32_t p) {
    return (int)(((p & 0xFF) * 30u + ((p >> 8) & 0xFF) * 59u + ((p >> 16) & 0xFF) * 11u) / 100u);
}

/* Distance from (px, py) to the segment (ax, ay)-(bx, by). */
static float seg_dist(float px, float py, float ax, float ay, float bx, float by) {
    float vx = bx - ax, vy = by - ay, wx = px - ax, wy = py - ay;
    float l2 = vx * vx + vy * vy, t = l2 > 0.0f ? (wx * vx + wy * vy) / l2 : 0.0f;
    if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
    float dx = wx - t * vx, dy = wy - t * vy;
    return sqrtf(dx * dx + dy * dy);
}

/* Letters A, B, X, Y as strokes in a unit square (x right, y down, -1..1), rasterised by
 * the code: nothing of the game's art, no font. Returns the distance to the nearest stroke
 * in unit-square units. */
static float letter_dist(char L, float u, float v) {
    static const float A[][4] = { {-1, 1, 0, -1}, {0, -1, 1, 1}, {-0.55f, 0.35f, 0.55f, 0.35f} };
    static const float B[][4] = {
        {-0.7f, -1, -0.7f, 1}, {-0.7f, -1, 0.15f, -1}, {0.15f, -1, 0.62f, -0.85f}, {0.62f, -0.85f, 0.78f, -0.5f},
        {0.78f, -0.5f, 0.62f, -0.15f}, {0.62f, -0.15f, 0.15f, 0}, {0.15f, 0, -0.7f, 0},
        {0.15f, 0, 0.72f, 0.15f}, {0.72f, 0.15f, 0.9f, 0.5f}, {0.9f, 0.5f, 0.72f, 0.85f},
        {0.72f, 0.85f, 0.15f, 1}, {0.15f, 1, -0.7f, 1} };
    static const float X[][4] = { {-0.9f, -1, 0.9f, 1}, {-0.9f, 1, 0.9f, -1} };
    static const float Y[][4] = { {-0.95f, -1, 0, -0.05f}, {0.95f, -1, 0, -0.05f}, {0, -0.05f, 0, 1} };
    const float (*sg)[4]; int n;
    switch (L) {
    case 'A': sg = A; n = 3; break;
    case 'B': sg = B; n = 12; break;
    case 'X': sg = X; n = 2; break;
    case 'Y': sg = Y; n = 3; break;
    default: return 9.0f;
    }
    float d = 9.0f;
    for (int i = 0; i < n; i++) {
        float e = seg_dist(u, v, sg[i][0], sg[i][1], sg[i][2], sg[i][3]);
        if (e < d) d = e;
    }
    return d;
}

/* Redraw the symbol of one disc glyph over its dark button: ring ('O'), cross ('X') or the
 * letter `kind` ('A', 'B', 'x' = letter X, 'Y'), in `rgb` (0xRRGGBB, 0 = the glyph's own symbol
 * colour). `rot` quarter turns clockwise: the texture is stored turned and drawn upright. */
static void glyph_paint(uint32_t *px, int stride, int x0, int y0, int gw, int gh, char kind,
                        uint32_t rgb, int rot) {
    /* Symbol colour: the mean of the bright opaque texels; button colour: of
     * the dark ones. Both are read from the glyph, so nothing is invented. */
    uint32_t sym = 0, dark = 0;
    long sl = 0, dl = 0, sr = 0, sg = 0, sb = 0, dr = 0, dg = 0, db = 0;
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            uint32_t p = px[(size_t)(y0 + y) * (size_t)stride + (size_t)(x0 + x)];
            if ((p >> 24) < 0xE0) continue;
            int l = px_lum(p);
            if (l > 120) { sl++; sr += p & 0xFF; sg += (p >> 8) & 0xFF; sb += (p >> 16) & 0xFF; }
            else if (l < 50) { dl++; dr += p & 0xFF; dg += (p >> 8) & 0xFF; db += (p >> 16) & 0xFF; }
        }
    if (!sl || !dl) return;
    sym = 0xFF000000u | (uint32_t)(sr / sl) | ((uint32_t)(sg / sl) << 8) | ((uint32_t)(sb / sl) << 16);
    if (rgb) sym = 0xFF000000u | ((rgb & 0xFF) << 16) | (rgb & 0xFF00u) | ((rgb >> 16) & 0xFF);   /* to 0xAABBGGRR */
    dark = 0xFF000000u | (uint32_t)(dr / dl) | ((uint32_t)(dg / dl) << 8) | ((uint32_t)(db / dl) << 16);
    const float cx = (gw - 1) * 0.5f, cy = (gh - 1) * 0.5f;
    const float rin = gw * 0.37f, arm = gw * 0.26f, hw = gw * 0.07f + 0.5f;
    const float rring = gw * 0.27f, thick = gw * 0.085f + 0.4f;
    const float lh = gw * 0.27f, lw = gw * 0.235f, lt = gw * 0.072f + 0.55f;
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            uint32_t *p = &px[(size_t)(y0 + y) * (size_t)stride + (size_t)(x0 + x)];
            float dx = x - cx, dy = y - cy;
            float r = sqrtf(dx * dx + dy * dy);
            if ((*p >> 24) < 0xE0 || r > rin) continue;   /* rim and surroundings stay */
            float cov = 0.0f;
            if (kind == 'X') {
                float d1 = fabsf(dx - dy) * 0.70710678f, d2 = fabsf(dx + dy) * 0.70710678f;
                float d = d1 < d2 ? d1 : d2;
                if (fabsf(dx) <= arm + 0.5f && fabsf(dy) <= arm + 0.5f)
                    cov = hw + 0.5f - d;
            } else if (kind == 'O') {
                cov = thick * 0.5f + 0.5f - fabsf(r - rring);
            } else {
                float rx = dx, ry = dy;                    /* undo the texture's turn */
                for (int k = 0; k < (rot & 3); k++) { float t = rx; rx = ry; ry = -t; }
                float d = letter_dist(kind == 'x' ? 'X' : kind, rx / lw, ry / lh);
                /* d is in unit-square units: scale by the half size of that axis (the mean) */
                cov = lt * 0.5f + 0.5f - d * (lw + lh) * 0.5f;
            }
            if (cov < 0.0f) cov = 0.0f;
            if (cov > 1.0f) cov = 1.0f;
            uint32_t out = 0xFF000000u;
            for (int c = 0; c < 24; c += 8) {
                float a = (float)((dark >> c) & 0xFF), b = (float)((sym >> c) & 0xFF);
                out |= (uint32_t)(a + (b - a) * cov + 0.5f) << c;
            }
            *p = out;
        }
}


/* ---- Button pills (round 36b): START, SELECT and the shoulder buttons ---------------------------
 * The game draws them as small pills with a word in them. The pill (shape, rim, gradient) stays;
 * the word's box is erased row by row (a blend of the two texels just outside the box, which keeps a
 * gradient face and a black pill as they are) and the new label is drawn in it from geometry:
 * bars, squares, plus, minus and four stroked characters. Nothing of any maker's art or font. */

static float sd_box(float x, float y, float hx, float hy, float r) {      /* signed distance, rounded box */
    float qx = fabsf(x) - (hx - r), qy = fabsf(y) - (hy - r);
    float ox = qx > 0.0f ? qx : 0.0f, oy = qy > 0.0f ? qy : 0.0f;
    float in = qx > qy ? qx : qy;
    return sqrtf(ox * ox + oy * oy) + (in < 0.0f ? in : 0.0f) - r;
}

static float stroke_dist(const float (*sg)[4], int n, float x, float y) {
    float d = 9.0f;
    for (int i = 0; i < n; i++) {
        float e = seg_dist(x, y, sg[i][0], sg[i][1], sg[i][2], sg[i][3]);
        if (e < d) d = e;
    }
    return d;
}

/* Characters of the shoulder labels as strokes in a unit box (x right, y down, 0..1). */
static const float PC_L[][4] = { {0, 0, 0, 1}, {0, 1, 1, 1} };
static const float PC_R[][4] = { {0, 1, 0, 0}, {0, 0, 0.72f, 0}, {0.72f, 0, 1, 0.14f}, {1, 0.14f, 1, 0.36f},
                                 {1, 0.36f, 0.72f, 0.5f}, {0.72f, 0.5f, 0, 0.5f}, {0.45f, 0.5f, 1, 1} };
static const float PC_B[][4] = { {0, 0, 0, 1}, {0, 0, 0.72f, 0}, {0.72f, 0, 1, 0.12f}, {1, 0.12f, 1, 0.38f},
                                 {1, 0.38f, 0.72f, 0.5f}, {0.72f, 0.5f, 0, 0.5f}, {0.72f, 0.5f, 1, 0.62f},
                                 {1, 0.62f, 1, 0.88f}, {1, 0.88f, 0.72f, 1}, {0.72f, 1, 0, 1} };
static const float PC_1[][4] = { {0.6f, 0, 0.6f, 1}, {0.6f, 0, 0.1f, 0.28f} };
/* Keyboard keycaps ("ENT", "ESC", "TAB", "CTL"), '^' the Shift arrow and '<' the Backspace one. */
static const float PC_A[][4] = { {0, 1, 0.5f, 0}, {0.5f, 0, 1, 1}, {0.2f, 0.62f, 0.8f, 0.62f} };
static const float PC_C[][4] = { {1, 0.1f, 0.7f, 0}, {0.7f, 0, 0.25f, 0}, {0.25f, 0, 0, 0.25f}, {0, 0.25f, 0, 0.75f}, {0, 0.75f, 0.25f, 1}, {0.25f, 1, 0.7f, 1}, {0.7f, 1, 1, 0.9f} };
static const float PC_E[][4] = { {0, 0, 0, 1}, {0, 0, 1, 0}, {0, 0.5f, 0.75f, 0.5f}, {0, 1, 1, 1} };
static const float PC_N[][4] = { {0, 1, 0, 0}, {0, 0, 1, 1}, {1, 1, 1, 0} };
static const float PC_S[][4] = { {1, 0.12f, 0.75f, 0}, {0.75f, 0, 0.2f, 0}, {0.2f, 0, 0, 0.2f}, {0, 0.2f, 0.2f, 0.47f}, {0.2f, 0.47f, 0.8f, 0.53f}, {0.8f, 0.53f, 1, 0.8f}, {1, 0.8f, 0.8f, 1}, {0.8f, 1, 0.25f, 1}, {0.25f, 1, 0, 0.88f} };
static const float PC_T[][4] = { {0, 0, 1, 0}, {0.5f, 0, 0.5f, 1} };
static const float PC_SHIFT[][4] = { {0.5f, 0, 0, 0.5f}, {0.5f, 0, 1, 0.5f}, {0, 0.5f, 0.28f, 0.5f}, {1, 0.5f, 0.72f, 0.5f}, {0.28f, 0.5f, 0.28f, 1}, {0.72f, 0.5f, 0.72f, 1}, {0.28f, 1, 0.72f, 1} };
static const float PC_BKSP[][4] = { {0, 0.5f, 0.45f, 0.05f}, {0, 0.5f, 0.45f, 0.95f}, {0, 0.5f, 1, 0.5f} };

/* Coverage (0..1) of a pill label at (x, y), in texels from the box centre; `ppt` = pixels per texel. */
static float pill_label_cov(const char *lb, float x, float y, float ppt) {
    float d = 9.0f, thick = 1.3f;
    if (lb[0] == 'M' && !lb[1]) {                                   /* Menu: three bars */
        for (int i = -1; i <= 1; i++) {
            float e = sd_box(x, y - 2.9f * (float)i, 4.0f, 0.7f, 0.25f);
            if (e < d) d = e;
        }
        return fminf(fmaxf(0.5f - d * ppt, 0.0f), 1.0f);
    }
    if (lb[0] == 'V' && !lb[1]) {                                   /* View: two squares, the front one on top */
        const float hs = 2.4f, off = 1.4f, st = 1.15f;
        float back = fabsf(sd_box(x + off, y + off, hs, hs, 0.7f)) - st * 0.5f;
        float frontin = sd_box(x - off, y - off, hs + st * 0.5f + 0.55f, hs + st * 0.5f + 0.55f, 0.9f);
        float front = fabsf(sd_box(x - off, y - off, hs, hs, 0.7f)) - st * 0.5f;
        float cb = fminf(fmaxf(0.5f - back * ppt, 0.0f), 1.0f);
        float cm = fminf(fmaxf(0.5f + frontin * ppt, 0.0f), 1.0f);       /* 1 outside the front square's margin */
        float cf = fminf(fmaxf(0.5f - front * ppt, 0.0f), 1.0f);
        return fmaxf(cb * cm, cf);
    }
    if (lb[0] == '+' && !lb[1]) {
        d = fminf(sd_box(x, y, 3.9f, 0.8f, 0.2f), sd_box(x, y, 0.8f, 3.9f, 0.2f));
        return fminf(fmaxf(0.5f - d * ppt, 0.0f), 1.0f);
    }
    if (lb[0] == '-' && !lb[1]) {
        d = sd_box(x, y, 3.9f, 0.8f, 0.2f);
        return fminf(fmaxf(0.5f - d * ppt, 0.0f), 1.0f);
    }
    /* text: cap height 7.6 texels, italic like the game's own labels */
    const float ch = 7.6f, adv = 0.64f * ch, gap = 1.3f;
    int n = 0;
    float widths[3], total = 0.0f;
    for (; n < 3 && lb[n]; n++) {
        widths[n] = lb[n] == '1' ? 0.5f * ch : adv;
        total += widths[n] + (n ? gap : 0.0f);
    }
    if (!n) return 0.0f;
    float xs = x + 0.17f * y + total * 0.5f;                       /* shear, then from the text's left edge */
    float v = (y + ch * 0.5f) / ch, pen = 0.0f;
    for (int i = 0; i < n; i++) {
        float u = (xs - pen) / widths[i];
        const float (*sg)[4]; int ns;
        switch (lb[i]) {
        case 'L': sg = PC_L; ns = 2; break;
        case 'R': sg = PC_R; ns = 7; break;
        case 'B': sg = PC_B; ns = 10; break;
        case '1': sg = PC_1; ns = 2; break;
        case 'A': sg = PC_A; ns = 3; break;
        case 'C': sg = PC_C; ns = 7; break;
        case 'E': sg = PC_E; ns = 4; break;
        case 'N': sg = PC_N; ns = 3; break;
        case 'S': sg = PC_S; ns = 9; break;
        case 'T': sg = PC_T; ns = 2; break;
        case '^': sg = PC_SHIFT; ns = 7; break;
        case '<': sg = PC_BKSP; ns = 3; break;
        default: sg = NULL; ns = 0; break;
        }
        if (sg) {
            float e = stroke_dist(sg, ns, u, v);                    /* unit-box distance */
            float k = (widths[i] + ch) * 0.5f;                      /* back to texels (mean of the two axes) */
            if (e * k < d) d = e * k;
        }
        pen += widths[i] + gap;
    }
    return fminf(fmaxf((thick * 0.5f - d) * ppt + 0.5f, 0.0f), 1.0f);
}

static void pill_paint(uint32_t *px, int stride, int ph, int X, int Y, int W, int H, int s, const char *label,
                       uint32_t rgb) {
    if (X < 1 || Y < 0 || X + W + 1 > stride || Y + H > ph) return;
    /* An upscaled pack smears the word a couple of texels past the box: erase that margin too, each row
     * blended between the farthest opaque texels within it (texels outside the pill are skipped, so the
     * rim stays). Native textures (s = 1) keep the box and its two neighbours. */
    /* the game's word sits lower in its box than the box's middle: the new label is centred on the word's rows */
    int iy0 = -1, iy1 = -1;
    for (int y = 0; y < H; y++) {
        const size_t row = (size_t)(Y + y) * (size_t)stride;
        const uint32_t e = px[row + (size_t)(X - 1)];
        if ((e >> 24) < 0xE0) continue;
        for (int x = 0; x < W; x++) {
            const uint32_t q = px[row + (size_t)(X + x)];
            int d = 0;
            for (int c = 0; c < 24; c += 8) d += abs((int)((q >> c) & 0xFF) - (int)((e >> c) & 0xFF));
            if ((q >> 24) >= 0xE0 && d > 144) { if (iy0 < 0) iy0 = y; iy1 = y; break; }
        }
    }
    const int m = s > 1 ? 2 * s - 1 : 0;
    for (int y = Y - m; y < Y + H + m; y++) {
        if (y < 0 || y >= ph) continue;
        const size_t row = (size_t)y * (size_t)stride;
        int la = -1, rb = -1;
        for (int x = X - m - 1 < 0 ? 0 : X - m - 1; x < X && la < 0; x++)
            if ((px[row + (size_t)x] >> 24) >= 0xE0) la = x;
        for (int x = X + W + m >= stride ? stride - 1 : X + W + m; x >= X + W && rb < 0; x--)
            if ((px[row + (size_t)x] >> 24) >= 0xE0) rb = x;
        if (la < 0 && rb < 0) continue;
        const uint32_t a = px[row + (size_t)(la >= 0 ? la : rb)], b = px[row + (size_t)(rb >= 0 ? rb : la)];
        if (la < 0) la = X - 1;
        if (rb < 0) rb = X + W;
        const int ew = rb - la - 1;
        for (int x = 0; x < ew; x++) {
            uint32_t *p = &px[row + (size_t)(la + 1 + x)];
            if ((*p >> 24) < 0xE0) continue;
            int t = ew > 1 ? x * 256 / (ew - 1) : 0;
            uint32_t o = 0xFF000000u;
            for (int c = 0; c < 24; c += 8)
                o |= (uint32_t)((((a >> c) & 0xFF) * (256 - t) + ((b >> c) & 0xFF) * t) >> 8) << c;
            *p = o;
        }
    }
    uint32_t col = rgb ? (0xFF000000u | ((rgb & 0xFF) << 16) | (rgb & 0xFF00u) | ((rgb >> 16) & 0xFF)) : 0xFF181818u;
    const float cx = (float)X + (float)W * 0.5f, cy = iy0 >= 0 ? (float)Y + (float)(iy0 + iy1 + 1) * 0.5f : (float)Y + (float)H * 0.5f;
    const int pad = s;                                              /* an icon may be a little taller than the box */
    for (int y = Y - pad; y < Y + H + pad; y++)
        for (int x = X - pad; x < X + W + pad; x++) {
            if (y < 0 || y >= ph || x < 0 || x >= stride) continue;
            uint32_t *p = &px[(size_t)y * (size_t)stride + (size_t)x];
            if ((*p >> 24) < 0xE0) continue;
            float c = pill_label_cov(label, ((float)x + 0.5f - cx) / (float)s, ((float)y + 0.5f - cy) / (float)s, (float)s);
            if (c <= 0.0f) continue;
            uint32_t out = 0xFF000000u;
            for (int sh = 0; sh < 24; sh += 8) {
                float o0 = (float)((*p >> sh) & 0xFF), n0 = (float)((col >> sh) & 0xFF);
                out |= (uint32_t)(o0 + (n0 - o0) * c + 0.5f) << sh;
            }
            *p = out;
        }
}

/* A keyboard key on a face glyph: the disc turns dark and carries the key's name in white. */
static void key_paint(uint32_t *px, int stride, int x0, int y0, int gw, int gh, const char *label, int rot) {
    const int n = (int)strlen(label);
    const float cx = (gw - 1) * 0.5f, cy = (gh - 1) * 0.5f, rin = gw * 0.48f;
    const float ppt = (float)gw / (7.0f * (float)n + 3.0f);        /* pixels per unit of pill_label_cov: the text spans the disc */
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            uint32_t *p = &px[(size_t)(y0 + y) * (size_t)stride + (size_t)(x0 + x)];
            const float dx = (float)x - cx, dy = (float)y - cy;
            if ((*p >> 24) < 0xE0 || sqrtf(dx * dx + dy * dy) > rin) continue;
            float rx = dx, ry = dy;                            /* undo the texture's turn, as glyph_paint does */
            for (int k = 0; k < (rot & 3); k++) { float t = rx; rx = ry; ry = -t; }
            const float c = pill_label_cov(label, rx / ppt, ry / ppt, ppt);
            const uint32_t v = (uint32_t)(24.0f + (255.0f - 24.0f) * c + 0.5f);
            *p = 0xFF000000u | v | (v << 8) | (v << 16);
        }
}

/* Apply every rule of `key` to the uploaded copy, `s` times the original size, as the current
 * map says. `src` is an untouched copy of the same texture (a rectangle's look can be another
 * rectangle's pixels: the circle glyph of a pair becomes the cross glyph, exactly). */
static void glyph_rewrite(uint32_t *px, const uint32_t *src, int up_w, int s, uint64_t key, int w, int h) {
    const psp_glyph_map *m = &g_gmap[g_gmap_cur];
    for (int i = 0; i < g_glyph_n; i++) {
        const psp_glyph_rule *r = &g_glyph_rules[i];
        if (r->key != key || r->w != w || r->h != h) continue;
        const int si = glyph_sym_index(r->sym);
        if (si < 0) continue;
        const psp_glyph_look *lk = &m->look[si];
        const int gw = r->gw * s, gh = r->gh * s;
        if (si >= 4) {                                          /* a button pill: START, SELECT, L, R */
            if (lk->label[0])
                pill_paint(px, up_w, h * s, r->x * s, r->y * s, gw, gh, s, lk->label, lk->rgb);
            continue;
        }
        if (lk->label[0]) {
            key_paint(px, up_w, r->x * s, r->y * s, gw, gh, lk->label, r->rot);
        } else if (lk->letter) {
            glyph_paint(px, up_w, r->x * s, r->y * s, gw, gh, lk->letter, lk->rgb, r->rot);
        } else if (lk->shows && lk->shows != r->sym) {
            const psp_glyph_rule *o = NULL;                 /* a rectangle of this texture that holds that symbol */
            for (int j = 0; j < g_glyph_n; j++) {
                const psp_glyph_rule *q = &g_glyph_rules[j];
                if (q->key == key && q->w == w && q->h == h && q->sym == lk->shows && q->gw == r->gw && q->gh == r->gh && q->rot == r->rot) { o = q; break; }
            }
            if (o) {
                for (int y = 0; y < gh; y++)
                    for (int x = 0; x < gw; x++)
                        px[(size_t)(r->y * s + y) * (size_t)up_w + (size_t)(r->x * s + x)] =
                            src[(size_t)(o->y * s + y) * (size_t)up_w + (size_t)(o->x * s + x)];
            } else if (lk->shows == 'x' || lk->shows == 'o') {
                glyph_paint(px, up_w, r->x * s, r->y * s, gw, gh, lk->shows == 'x' ? 'X' : 'O', 0, 0);
            }
        }
    }
}

/* ---- BGA smoothing (psp_render_bga_smooth) ------------------------------- */
/* The background video is a 512x512 8888 VRAM texture rewritten every second
 * vblank. On the vblank a new frame N(k) arrives the screen keeps showing
 * N(k-1); on the next one it shows (N(k-1)+N(k))/2; then N(k) from the next
 * arrival on. The cost is one vblank of delay for the video alone. */
static struct {
    uint32_t *prev, *cur;
    int       valid, slot, phase;
    uint64_t  hash, vb;
    uint64_t  n_arrive, n_blend;
    double    ms;
} g_bga;

static double bga_now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

static int bga_candidate(const psp_draw_state *st) {
    return psp_render_bga_smooth && st->tex_enable && st->tex_fmt == PSP_TPSM_8888 &&
           !st->tex_swizzle && st->tex_w == 512 && st->tex_h == 512 &&
           (st->tex_addr & PSP_ADDR_MASK) >= PSP_VRAM_BASE && psp_scene_is_gameplay();
}

static void bga_avg(uint32_t *d, const uint32_t *a, const uint32_t *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        d[i] = ((a[i] >> 1) & 0x7F7F7F7Fu) + ((b[i] >> 1) & 0x7F7F7F7Fu) + (a[i] & b[i] & 0x01010101u);
}

/* Unchanged video content on a later vblank: refresh the cache entry with the
 * blend (first time) or the new frame. Returns the slot, or -1 if this is not
 * that case and the normal path must run. */
static int bga_hold(const psp_draw_state *st, uint64_t data_hash) {
    if (!g_bga.valid || data_hash != g_bga.hash) return -1;
    int slot = g_bga.slot;
    vk_tex_entry *e = &g_tex_cache[slot];
    if (!e->used || e->tex_addr != (st->tex_addr & PSP_ADDR_MASK) || e->data_hash != data_hash ||
        e->tex_w != 512 || e->tex_h != 512) { g_bga.valid = 0; return -1; }
    uint64_t vb = psp_display_vblanks();
    if (vb != g_bga.vb && g_bga.phase < 2) {
        double t0 = bga_now_ms();
        if (e->batch_used == g_batch_id) vk_flush();
        uint32_t bytes = 512u * 512u * 4u;
        uint32_t off = (g_tex_staging_off + 3u) & ~3u;
        if (off + bytes > g_tex_cap || g_num_tex_uploads >= MAX_TEX_UPLOADS) {
            vk_flush();
            off = (g_tex_staging_off + 3u) & ~3u;
        }
        uint32_t *dst = (uint32_t *)(g_tex_staging_ptr + off);
        if (g_bga.phase == 0) { bga_avg(dst, g_bga.prev, g_bga.cur, 512u * 512u); g_bga.n_blend++; }
        else memcpy(dst, g_bga.cur, bytes);
        g_bga.phase++;
        g_tex_staging_off = off + bytes;
        g_tex_uploads[g_num_tex_uploads++] = (vk_tex_upload){ slot, off, 512, 512 };
        g_bga.ms += bga_now_ms() - t0;
    }
    g_bga.vb = vb > g_bga.vb ? vb : g_bga.vb;
    e->last_used = ++g_use_tick;
    e->batch_used = g_batch_id;
    return slot;
}

/* A new video frame was decoded into `dst` (cache miss): keep it as the
 * newest, and upload the previous one instead. */
static void bga_arrive(uint32_t *dst, int slot, uint64_t data_hash) {
    double t0 = bga_now_ms();
    uint64_t vb = psp_display_vblanks();
    size_t n = 512u * 512u;
    if (!g_bga.cur) { g_bga.cur = malloc(n * 4); g_bga.prev = malloc(n * 4); }
    if (!g_bga.cur || !g_bga.prev) return;
    if (g_bga.valid && vb - g_bga.vb > 8) g_bga.valid = 0;     /* new song, stale frames */
    if (g_bga.valid) memcpy(g_bga.prev, g_bga.cur, n * 4);
    else memcpy(g_bga.prev, dst, n * 4);
    memcpy(g_bga.cur, dst, n * 4);
    memcpy(dst, g_bga.prev, n * 4);
    g_bga.valid = 1; g_bga.slot = slot; g_bga.hash = data_hash; g_bga.vb = vb; g_bga.phase = 0;
    g_bga.n_arrive++;
    g_bga.ms += bga_now_ms() - t0;
    static int stats = -1;
    if (stats < 0) stats = getenv("EMOTIONALSENSE_BGA_STATS") != NULL;
    if (stats && g_bga.n_arrive % 120 == 0)
        psp_log("bga: arrivals=%llu blends=%llu cost=%.3f ms per arrival (%.3f ms/s at 30 arrivals/s)\n",
                (unsigned long long)g_bga.n_arrive, (unsigned long long)g_bga.n_blend,
                g_bga.ms / (double)g_bga.n_arrive, 30.0 * g_bga.ms / (double)g_bga.n_arrive);
}

/* ---- Video upscale (psp_render_video_fsr) ---------------------------------- */
/* The video picture (480x272 in a 512x512 VRAM texture) goes through two compute passes over buffers, EASU then RCAS
 * (shaders/video_fsr.comp), and into an image `k` times as large that is drawn like a pack texture (uv_scale). It runs once
 * per new video frame, not per presented frame. */
extern uint32_t psp_render_video_addr;
#define VFSR_TAG 0x56465352              /* vk_tex_entry.img_src of such an image */
#define VFSR_MAX (4 * 480 + 2)           /* two spare texels for the bilinear sample at the picture's edge */
static struct {
    int                   state;         /* 0 not tried, 1 ready, -1 unavailable */
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      layout;
    VkPipeline            pipe;
    VkDescriptorPool      pool;
    VkDescriptorSet       set[2];        /* staging -> a (EASU), a -> b (RCAS) */
    VkBuffer              buf[2];
    VkDeviceMemory        mem[2];
} g_vfsr;

typedef struct { int32_t src_off, src_stride, src_w, src_h, out_w, out_h, scale, pass; } vfsr_push;

static int vfsr_init(void) {
    if (g_vfsr.state) return g_vfsr.state > 0;
    g_vfsr.state = -1;
    for (int i = 0; i < 2; i++) {
        const VkDeviceSize n = (VkDeviceSize)VFSR_MAX * (4 * 272 + 2) * 4u;
        if (create_buffer(i ? "video1" : "video0", n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &g_vfsr.buf[i], &g_vfsr.mem[i], NULL, NULL, NULL) != 0)
            return 0;
    }
    const VkDescriptorSetLayoutBinding b[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    const VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = b };
    if (vkCreateDescriptorSetLayout(g_dev, &dslci, NULL, &g_vfsr.dsl) != VK_SUCCESS) return 0;
    const VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(vfsr_push) };
    const VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
        .pSetLayouts = &g_vfsr.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    if (vkCreatePipelineLayout(g_dev, &plci, NULL, &g_vfsr.layout) != VK_SUCCESS) return 0;
    VkShaderModule mod;
    const VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(g_vk_video_fsr_spv), .pCode = g_vk_video_fsr_spv };
    if (vkCreateShaderModule(g_dev, &smci, NULL, &mod) != VK_SUCCESS) return 0;
    const VkComputePipelineCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = mod, .pName = "main" },
        .layout = g_vfsr.layout };
    const VkResult pr = vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpci, NULL, &g_vfsr.pipe);
    vkDestroyShaderModule(g_dev, mod, NULL);
    if (pr != VK_SUCCESS) return 0;
    const VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 4 };
    const VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &dps };
    if (vkCreateDescriptorPool(g_dev, &dpci, NULL, &g_vfsr.pool) != VK_SUCCESS) return 0;
    const VkBuffer chain[3] = { g_tex_staging_buf, g_vfsr.buf[0], g_vfsr.buf[1] };
    for (int i = 0; i < 2; i++) {
        const VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = g_vfsr.pool, .descriptorSetCount = 1, .pSetLayouts = &g_vfsr.dsl };
        if (vkAllocateDescriptorSets(g_dev, &dsai, &g_vfsr.set[i]) != VK_SUCCESS) return 0;
        for (int k = 0; k < 2; k++) {
            const VkDescriptorBufferInfo bi = { .buffer = chain[i + k], .range = VK_WHOLE_SIZE };
            const VkWriteDescriptorSet w = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_vfsr.set[i],
                .dstBinding = (uint32_t)k, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi };
            vkUpdateDescriptorSets(g_dev, 1, &w, 0, NULL);
        }
    }
    g_vfsr.state = 1;
    psp_report("vulkan: video upscale on (FSR 1.0 + sharpening)\n");
    return 1;
}

static int vfsr_scale(void) { return g_scale >= 3 ? 4 : 2; }     /* a power of two: the draw wraps with a mask */

static int vfsr_candidate(const psp_draw_state *st) {
    return psp_render_video_fsr && g_scale > 1 && st->tex_enable && st->tex_fmt == PSP_TPSM_8888 && !st->tex_swizzle &&
           st->tex_w == 512 && st->tex_h == 512 && st->tex_bw == 512 && psp_render_video_addr &&
           (st->tex_addr & PSP_ADDR_MASK) == psp_render_video_addr && vfsr_init();
}

/* Records the two passes over the 512x512 picture at byte `off` of the staging buffer, and the copy into `image`
 * (already in TRANSFER_DST_OPTIMAL). */
static void vfsr_record(VkCommandBuffer cmd, VkDeviceSize off, VkImage image, int k) {
    const int ow = 480 * k + 2, oh = 272 * k + 2;
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    /* the buffers are shared by every frame: wait for the one before */
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vfsr.pipe);
    for (int pass = 0; pass < 2; pass++) {
        const vfsr_push pc = pass == 0
            ? (vfsr_push){ (int32_t)(off / 4u), 512, 480, 272, ow, oh, k, 0 }
            : (vfsr_push){ 0, ow, ow, oh, ow, oh, k, 1 };
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vfsr.layout, 0, 1, &g_vfsr.set[pass], 0, NULL);
        vkCmdPushConstants(cmd, g_vfsr.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cmd, (uint32_t)(ow + 7) / 8u, (uint32_t)(oh + 7) / 8u, 1);
        mb.dstAccessMask = pass == 0 ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             pass == 0 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    const VkBufferImageCopy bic = { .bufferRowLength = (uint32_t)ow,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { (uint32_t)ow, (uint32_t)oh, 1 } };
    vkCmdCopyBufferToImage(cmd, g_vfsr.buf[1], image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
}

/* ---- Real-time texture upscale (round 41, U3) ---------------------------------------------------------
 *
 * --tex-upscale lanczos: a texture the pack has no file for is upscaled 4x by a helper thread and swapped in when ready, the
 * same way a pack texture is (vk_pack_entry, uv_scale 4). Priority: pack, then this, then the game's own. Only textures
 * that come back: one is queued when the same (address, content) is seen in three different batches, which keeps out
 * what the game generates per frame (text, counters); VRAM (video) is never taken. Until the result is ready the original is
 * drawn; the cache entry of the original is not a hit once the result exists (resolve_texture compares the scale). */
#define UP_MAX 1024
#define UP_QUEUE 64
#define UP_SEEN 4096

static pthread_mutex_t g_up_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_up_cv = PTHREAD_COND_INITIALIZER;
static vk_pack_entry   g_up[UP_MAX];                 /* the results (under g_up_m) */
static struct { uint64_t key; uint32_t *px; int w, h; } g_up_q[UP_QUEUE];
static int             g_up_qn;
static int             g_up_started, g_up_used, g_up_over;
static uint64_t        g_up_bytes, g_up_ns;
static struct { uint64_t key; uint32_t addr; uint64_t batch; uint8_t seen; } g_up_seen[UP_SEEN];

static uint64_t up_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static void *up_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_up_m);
    for (;;) {
        while (g_up_qn == 0 && !g_aux_stop) pthread_cond_wait(&g_up_cv, &g_up_m);
        if (g_aux_stop) break;
        const uint64_t key = g_up_q[0].key;
        uint32_t *src = g_up_q[0].px;
        const int w = g_up_q[0].w, h = g_up_q[0].h;
        memmove(&g_up_q[0], &g_up_q[1], (size_t)(g_up_qn - 1) * sizeof g_up_q[0]);
        g_up_qn--;
        const uint64_t bytes = (uint64_t)w * 4u * (uint64_t)h * 4u * 4u;
        const int room = g_up_bytes + bytes <= g_pack_limit;
        pthread_mutex_unlock(&g_up_m);
        uint32_t *out = room ? malloc(bytes) : NULL;
        const uint64_t t0 = up_now_ns();
        if (out && psp_tex_upscale(src, w, h, 4, out) != 0) { free(out); out = NULL; }
        const uint64_t dt = up_now_ns() - t0;
        free(src);
        pthread_mutex_lock(&g_up_m);
        if (!room && !g_up_over) {
            g_up_over = 1;
            psp_log("tex upscale: over the %llu MiB budget, keeping the original textures\n", (unsigned long long)(g_pack_limit >> 20));
        }
        if (out) {
            uint32_t i = pack_slot(key);
            int placed = 0;
            for (int probe = 0; probe < 64 && !placed; probe++, i = (i + 1u) & (UP_MAX - 1u)) {
                if (g_up[i].state == 0) {
                    g_up[i].key = key; g_up[i].px = out; g_up[i].w = w * 4; g_up[i].h = h * 4;
                    g_up[i].fmt = PSP_TEXFMT_RGBA; g_up[i].tag = PACK_TAG_UP; g_up[i].bytes = bytes;
                    __atomic_store_n(&g_up[i].state, 1, __ATOMIC_RELEASE);
                    placed = 1;
                }
            }
            if (placed) { g_up_used++; g_up_bytes += bytes; g_up_ns += dt; }
            else free(out);
        }
    }
    pthread_mutex_unlock(&g_up_m);
    return NULL;
}

static vk_pack_entry *up_lookup(uint64_t key) {
    uint32_t i = pack_slot(key);
    for (int probe = 0; probe < 64; probe++, i = (i + 1u) & (UP_MAX - 1u)) {
        if (__atomic_load_n(&g_up[i].state, __ATOMIC_ACQUIRE) == 0) return NULL;
        if (g_up[i].key == key) return &g_up[i];
    }
    return NULL;
}

/* One sighting of a texture the pack has not got. On the third, in a third batch, it is decoded and queued. */
static void up_note(const psp_draw_state *st, uint64_t key) {
    const int w = st->tex_w, h = st->tex_h;
    const uint32_t addr = st->tex_addr & PSP_ADDR_MASK;
    uint32_t i = (uint32_t)((key ^ ((uint64_t)addr * 0x9E3779B97F4A7C15ull)) >> 40) & (UP_SEEN - 1u);
    for (int probe = 0; probe < 32; probe++, i = (i + 1u) & (UP_SEEN - 1u)) {
        if (g_up_seen[i].seen == 0) {
            g_up_seen[i].key = key; g_up_seen[i].addr = addr; g_up_seen[i].batch = g_batch_id; g_up_seen[i].seen = 1;
            return;
        }
        if (g_up_seen[i].key != key || g_up_seen[i].addr != addr) continue;
        if (g_up_seen[i].batch == g_batch_id || g_up_seen[i].seen >= 3) return;
        g_up_seen[i].batch = g_batch_id;
        if (++g_up_seen[i].seen < 3) return;
        uint32_t *px = malloc((size_t)w * (size_t)h * 4u);
        if (!px) { g_up_seen[i].seen = 2; return; }
        tex_decode(st, px, w, h);
        pthread_mutex_lock(&g_up_m);
        if (!g_up_started) {
            if (aux_spawn(up_worker) == 0) g_up_started = 1;
        }
        if (g_up_started && g_up_qn < UP_QUEUE) {
            g_up_q[g_up_qn].key = key; g_up_q[g_up_qn].px = px; g_up_q[g_up_qn].w = w; g_up_q[g_up_qn].h = h;
            g_up_qn++;
            px = NULL;
            pthread_cond_signal(&g_up_cv);
        } else g_up_seen[i].seen = 2;       /* queue full: asked again in the next batch */
        pthread_mutex_unlock(&g_up_m);
        free(px);
        return;
    }
}

/* Which textures are worth it: the game's own art in main memory, not video (VRAM), not the 1x1 and 2x2 fills, and 4x of it
 * fits a staging slot. */
static int up_eligible(const psp_draw_state *st) {
    const uint32_t addr = st->tex_addr & PSP_ADDR_MASK;
    return psp_render_tex_upscale && st->tex_w >= 8 && st->tex_h >= 8 &&
           !(addr >= PSP_VRAM_BASE && addr < PSP_VRAM_BASE + PSP_VRAM_SIZE) &&
           (uint64_t)st->tex_w * (uint64_t)st->tex_h * 16u <= g_tex_cap;
}

void psp_tex_upscale_report(FILE *f) {
    if (!f || !g_up_started) return;
    pthread_mutex_lock(&g_up_m);
    fprintf(f, "tex upscale: lanczos, %d textures, %.1f MiB, %.1f ms each on average (helper thread)\n", g_up_used,
            (double)g_up_bytes / (1024.0 * 1024.0), g_up_used ? (double)g_up_ns / 1e6 / g_up_used : 0.0);
    pthread_mutex_unlock(&g_up_m);
}

/* A stretched fill (a few texels of UV over many pixels) taken from inside a glyph rectangle: the game
 * paints a dark translucent panel with the middle of a disc glyph. The glyph's new symbol would paint it
 * the symbol's colour, so such a draw uses the texture as the game made it. `uv` = u0, u1, v0, v1. */
static int glyph_fill(uint64_t key, int w, int h, const float *uv) {
    for (int i = 0; i < g_glyph_n; i++) {
        const psp_glyph_rule *r = &g_glyph_rules[i];
        if (r->key == key && r->w == w && r->h == h && uv[0] >= (float)r->x && uv[1] <= (float)(r->x + r->gw) &&
            uv[2] >= (float)r->y && uv[3] <= (float)(r->y + r->gh))
            return 1;
    }
    return 0;
}

static int resolve_texture(const psp_draw_state *st, const float *fill_uv) {
    {   /* scene changes, for holding a pack swap back during a song */
        const uint32_t sc = psp_scene_now();
        if (sc != g_scene_last) {
            g_scene_last = sc;
            __atomic_add_fetch(&g_scene_gen, 1u, __ATOMIC_RELAXED);
            if (sc != 3) pack_check_added();        /* never inside a song */
        }
    }
    if (st->clear || !st->tex_enable) {
        g_tex_cache[g_dummy_white_slot].batch_used = g_batch_id;
        return g_dummy_white_slot;
    }
    if (st->tex_fmt > PSP_TPSM_DXT5 || st->tex_w <= 0 || st->tex_h <= 0 || st->tex_bw <= 0) {
        (void)psp_tex_fetch(st, 0, 0); /* increments unsupported texel counter */
        g_tex_cache[g_dummy_magenta_slot].batch_used = g_batch_id;
        return g_dummy_magenta_slot;
    }

    uint32_t clut_meta = 0;
    int is_indexed = (st->tex_fmt >= PSP_TPSM_T4 && st->tex_fmt <= PSP_TPSM_T32);
    if (is_indexed) {
        clut_meta = (uint32_t)(st->clut_fmt & 3) |
                    ((uint32_t)(st->clut_shift & 0x1F) << 2) |
                    ((uint32_t)(st->clut_mask & 0xFF) << 8) |
                    ((uint32_t)(st->clut_start & 0x1F) << 16);
    }

    /* Fast path: if an entry with identical geometry/metadata was already
     * validated or uploaded in this batch, check data_hash to ensure dynamic
     * textures (canvas/animations) haven't changed in the same batch. */
    uint64_t clut_hash = 0;
    int clut_hashed = 0;
    uint64_t data_hash = hash_texture_data(st);
    if (is_indexed && st->clut) {
        clut_hash = fnv1a_bytes(st->clut, 1024);
        clut_hashed = 1;
    }

    if (g_tex_patch_n) {   /* typo touch-up: the guest's copy is corrected once, then it hashes (and dumps, and packs) as the fixed art */
        const uint64_t pk = dump_key(data_hash, clut_hash, st->tex_fmt, st->tex_w, st->tex_h);
        int changed = 0;   /* every patch of the key, in order; all match the original key; one rehash at the end */
        for (int i = 0; i < g_tex_patch_n; i++) {
            const psp_tex_patch *tp = &g_tex_patches[i];
            if (tp->key != pk || tp->w != st->tex_w || tp->h != st->tex_h) continue;
            const int ok = psp_tex_copy_rect(st, tp->sx, tp->sy, tp->dx, tp->dy, tp->cw, tp->ch);
            psp_log("tex patch: key=%016llx %s\n", (unsigned long long)pk, ok ? "applied" : "not applied (format or rectangle)");
            changed |= ok;
        }
        if (changed) data_hash = hash_texture_data(st);
    }

    /* A circle/cross swap changes the pixels, so the swapped copy is a
     * different cache entry from the original. The dump key and the pack
     * lookup below keep using the original hash. */
    const uint64_t data_hash_orig = data_hash;
    int glyph_swap = 0, gv = 0;
    const uint32_t gmap_id = g_gmap[g_gmap_cur].id;
    if (g_glyph_n && gmap_id) {
        const uint64_t gk = dump_key(data_hash, clut_hash, st->tex_fmt, st->tex_w, st->tex_h);
        if (glyph_has_rule(gk, st->tex_w, st->tex_h)) {
            if (fill_uv && glyph_fill(gk, st->tex_w, st->tex_h, fill_uv)) gv = 2;
            else {
                glyph_swap = 1; gv = 1;
                data_hash ^= GLYPH_SALT * (0x9E3779B97F4A7C15ull * gmap_id | 1ull);
            }
        }
    }

    const int bga = bga_candidate(st);
    if (bga && !glyph_swap) {
        int bs = bga_hold(st, data_hash);
        if (bs >= 0) return bs;
    }

    for (int i = 2; i < MAX_TEX_CACHE; i++) {
        vk_tex_entry *e = &g_tex_cache[i];
        if (!e->used || e->batch_used != g_batch_id) continue;
        if (e->tex_addr == (st->tex_addr & PSP_ADDR_MASK) &&
            e->tex_bw == st->tex_bw &&
            e->tex_w == st->tex_w &&
            e->tex_h == st->tex_h &&
            e->tex_fmt == st->tex_fmt &&
            e->tex_swizzle == st->tex_swizzle &&
            e->clut_meta == clut_meta &&
            e->clut_hash == clut_hash &&
            e->data_hash == data_hash) {
            e->last_used = ++g_use_tick;
            return i;
        }
    }

    if (is_indexed && st->clut && !clut_hashed) {
        clut_hash = fnv1a_bytes(st->clut, 1024);
    }

    tex_dump_note(st, data_hash_orig, clut_hash);
    {   /* EMOTIONALSENSE_TEX_TRACE=1: one line per texture resolved. */
        static int tr = -1;
        if (tr < 0) tr = getenv("EMOTIONALSENSE_TEX_TRACE") != NULL;
        if (tr)
            psp_log("tex: scene=%u addr=%08x fmt=%d %dx%d key=%016llx\n",
                    psp_scene_now(), st->tex_addr & PSP_ADDR_MASK, st->tex_fmt,
                    st->tex_w, st->tex_h,
                    (unsigned long long)dump_key(data_hash_orig, clut_hash, st->tex_fmt,
                                                 st->tex_w, st->tex_h));
    }

    const uint64_t pkey = dump_key(data_hash_orig, clut_hash, st->tex_fmt, st->tex_w, st->tex_h);
    vk_pack_entry *pack = pack_lookup(pkey, st->tex_w, st->tex_h);
    {   /* EMOTIONALSENSE_TEX_TRACE=1: the first time a key is answered from the pack */
        static int tr2 = -1;
        static uint64_t seen[256];
        static int nseen;
        if (tr2 < 0) tr2 = getenv("EMOTIONALSENSE_TEX_TRACE") != NULL;
        if (tr2 && pack && nseen < 256) {
            int k = 0;
            while (k < nseen && seen[k] != pkey) k++;
            if (k == nseen) { seen[nseen++] = pkey; psp_log("tex: pack hit key=%016llx scene=%u\n", (unsigned long long)pkey, psp_scene_now()); }
        }
    }
    if (!pack && up_eligible(st) && !(pack = up_lookup(pkey))) up_note(st, pkey);
    /* A pack texture larger than one staging slot (12 MiB with frames in flight) cannot be uploaded:
     * use the game's own texture instead of writing past the slot. */
    if (pack && pack->fmt != PSP_TEXFMT_RGBA && glyph_swap) {   /* the button rules repaint RGBA: no blocks to paint on */
        if (!g_pack_glyph_skipped++)
            psp_log("tex pack: a compressed file for a texture the button rules repaint is skipped (the converter leaves those as PNG)\n");
        pack = NULL;
    }
    if (pack && pack->bytes > g_tex_cap) pack = NULL;
    int up_w = pack ? pack->w : st->tex_w;
    int up_h = pack ? pack->h : st->tex_h;
    int uv_scale = pack ? up_w / st->tex_w : 1;
    /* Key names do not fit the game's 12-texel discs: such a texture is uploaded 4x (nearest, then repainted). */
    int key_up = 0;
    for (int i = 0; !pack && glyph_swap && i < 4; i++) key_up |= g_gmap[g_gmap_cur].look[i].label[0] != 0;
    if (key_up) {                               /* 4x, or less where that would not fit the staging slot (512x512) */
        uv_scale = 4;
        while (uv_scale > 1 && (uint64_t)st->tex_w * st->tex_h * 4u * uv_scale * uv_scale > g_tex_cap - 4096u) uv_scale /= 2;
        up_w = st->tex_w * uv_scale; up_h = st->tex_h * uv_scale;
    }
    const int pfmt = pack ? pack->fmt : PSP_TEXFMT_RGBA;
    int psrc = pack ? pack->tag : 0;
    const int video = !pack && !glyph_swap && vfsr_candidate(st);
    if (video) {
        uv_scale = vfsr_scale();
        up_w = st->tex_w * uv_scale;
        up_h = st->tex_h * uv_scale;
        psrc = VFSR_TAG;
    }

    /* A repainted texture keeps level 0 only: the rules paint the base level, a lower one would still show the original symbol */
    const int plev = pack && pack->levels > 1 && !glyph_swap ? pack->levels : 1;
    int match_same_geom = -1;
    for (int i = 2; i < MAX_TEX_CACHE; i++) {
        vk_tex_entry *e = &g_tex_cache[i];
        if (!e->used) continue;
        if (e->tex_addr == (st->tex_addr & PSP_ADDR_MASK) &&
            e->tex_bw == st->tex_bw &&
            e->tex_w == st->tex_w &&
            e->tex_h == st->tex_h &&
            e->tex_fmt == st->tex_fmt &&
            e->tex_swizzle == st->tex_swizzle &&
            e->gv == gv && (e->uv_scale > 0 ? e->uv_scale : 1) == uv_scale && e->img_src == psrc) {   /* the original of a texture whose upscale or pack file is ready is not a hit */
            if (e->clut_meta == clut_meta &&
                e->clut_hash == clut_hash &&
                e->data_hash == data_hash) {
                e->last_used = ++g_use_tick;
                e->batch_used = g_batch_id;
                return i;
            }
            if (e->batch_used != g_batch_id && e->img_w == up_w && e->img_h == up_h && e->img_fmt == pfmt && e->img_levels == plev && !xj_pinned(e))
                match_same_geom = i;
        }
    }

    uint32_t bytes_needed = pack && plev == pack->levels ? (uint32_t)pack->bytes
                          : video ? (uint32_t)st->tex_w * (uint32_t)st->tex_h * 4u      /* the source: the GPU makes the large one */
                          : (uint32_t)up_w * (uint32_t)up_h * 4u;   /* level 0 of an RGBA file when the levels are dropped */
    const uint32_t al = pfmt != PSP_TEXFMT_RGBA ? 15u : 3u;       /* a block copy starts on a multiple of the 16-byte block */

    /* Allocate the slot before sizing the staging area: alloc_tex_slot may flush the batch and move the cursor. */
    int slot = match_same_geom >= 0 ? match_same_geom : alloc_tex_slot(up_w, up_h, pfmt, plev);
    if (slot < 0) return g_dummy_white_slot;
    uint32_t aligned_off = (g_tex_staging_off + al) & ~al;
    if (aligned_off + bytes_needed > g_tex_cap || g_num_tex_uploads >= MAX_TEX_UPLOADS) {
        vk_flush();
        aligned_off = (g_tex_staging_off + al) & ~al;
    }
    if (aligned_off + bytes_needed > g_tex_cap) {   /* the slot cannot hold it (e.g. a texture larger than the staging slot) */
        psp_log("vulkan: texture upload of %u bytes does not fit the staging slot (%u); keeping the original\n", bytes_needed, g_tex_cap);
        return g_dummy_white_slot;
    }

    /* Decode texture into staging buffer */
    uint32_t *dst = (uint32_t *)(g_tex_staging_ptr + aligned_off);
    int w = st->tex_w, h = st->tex_h;
    if (pack) {
        memcpy(dst, pack->px, (size_t)bytes_needed);
    } else if (!st->tex_swizzle && st->tex_fmt == PSP_TPSM_8888) {
        for (int y = 0; y < h; y++) {
            uint32_t row_addr = st->tex_addr + (uint32_t)(y * st->tex_bw) * 4u;
            const void *src = psp_mem_ptr(row_addr, (uint32_t)w * 4u);
            if (src) {
                memcpy(dst + y * w, src, (size_t)w * 4u);
            } else {
                for (int x = 0; x < w; x++) dst[y * w + x] = psp_tex_fetch(st, x, y);
            }
        }
    } else {
        tex_decode(st, dst, w, h);
    }

    if (bga && !pack && !glyph_swap) bga_arrive(dst, slot, data_hash);
    if (key_up)                                 /* in place, from the last texel back */
        for (int y = up_h - 1; y >= 0; y--)
            for (int x = up_w - 1; x >= 0; x--) dst[(size_t)y * (size_t)up_w + (size_t)x] = dst[(y / 4) * w + x / 4];

    if (glyph_swap) {
        uint32_t *orig = malloc((size_t)up_w * (size_t)up_h * 4u);
        if (orig) {
            memcpy(orig, dst, (size_t)up_w * (size_t)up_h * 4u);
            {   /* the first repaints are logged (scripted routes check that the button rules did act) */
                static int nrep;
                if (nrep < 8)
                    psp_log("glyph repaint: n=%d key=%016llx map=%u\n", ++nrep, (unsigned long long)dump_key(data_hash_orig, clut_hash, st->tex_fmt,
                            st->tex_w, st->tex_h), gmap_id);
            }
            glyph_rewrite(dst, orig, up_w, uv_scale, dump_key(data_hash_orig, clut_hash, st->tex_fmt,
                                                              st->tex_w, st->tex_h), st->tex_w, st->tex_h);
            /* EMOTIONALSENSE_TEX_DUMP_GLYPH=<dir>: the rewritten copy, as <key>_m<map id>.png (a test aid: with the
             * internal scale at 1 it compares texel for texel with the dump of the original) */
            const char *gd = getenv("EMOTIONALSENSE_TEX_DUMP_GLYPH");
            if (gd && *gd) {
                char gp[600];
                snprintf(gp, sizeof gp, "%s/%016llx_m%u.png", gd,
                         (unsigned long long)dump_key(data_hash_orig, clut_hash, st->tex_fmt, st->tex_w, st->tex_h), gmap_id);
                psp_tex_png_write(gp, dst, up_w, up_h);
            }
            free(orig);
        }
    }

    g_tex_staging_off = aligned_off + bytes_needed;
    g_tex_uploads[g_num_tex_uploads++] = (vk_tex_upload){ slot, aligned_off, up_w, up_h };

    vk_tex_entry *e = &g_tex_cache[slot];
    e->tex_addr = st->tex_addr & PSP_ADDR_MASK;
    e->tex_bw = st->tex_bw;
    e->tex_w = st->tex_w;
    e->tex_h = st->tex_h;
    e->tex_fmt = st->tex_fmt;
    e->tex_swizzle = st->tex_swizzle;
    e->clut_meta = clut_meta;
    e->clut_hash = clut_hash;
    e->data_hash = data_hash;
    e->last_used = ++g_use_tick;
    e->batch_used = g_batch_id;
    e->uv_scale = uv_scale;
    e->img_src = psrc;
    e->gv = gv;
    e->dkey = pkey;
    return slot;
}

/* ---- Pipeline cache ------------------------------------------------------ */

static const VkCompareOp ZFUNC_MAP[8] = {
    VK_COMPARE_OP_NEVER,            /* 0 */
    VK_COMPARE_OP_ALWAYS,           /* 1 */
    VK_COMPARE_OP_EQUAL,            /* 2 */
    VK_COMPARE_OP_NOT_EQUAL,        /* 3 */
    VK_COMPARE_OP_LESS,             /* 4 */
    VK_COMPARE_OP_LESS_OR_EQUAL,    /* 5 */
    VK_COMPARE_OP_GREATER,          /* 6 */
    VK_COMPARE_OP_GREATER_OR_EQUAL  /* 7 */
};

static VkBlendFactor map_blend_factor(int code, int is_src, uint32_t fix, int *uses_const) {
    switch (code) {
    case 0:  return is_src ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_SRC_COLOR;
    case 1:  return is_src ? VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 2:
    case 6:  return VK_BLEND_FACTOR_SRC_ALPHA;
    case 3:
    case 7:  return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 4:
    case 8:  return VK_BLEND_FACTOR_DST_ALPHA;
    case 5:
    case 9:  return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    default: /* 10: SFIX / DFIX */
        if ((fix & 0xFFFFFFu) == 0x000000u) return VK_BLEND_FACTOR_ZERO;
        if ((fix & 0xFFFFFFu) == 0xFFFFFFu) return VK_BLEND_FACTOR_ONE;
        if (uses_const) *uses_const = 1;
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    }
}

static VkBlendOp map_blend_op(int op) {
    switch (op) {
    case 0:  return VK_BLEND_OP_ADD;
    case 1:  return VK_BLEND_OP_SUBTRACT;
    case 2:  return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 3:  return VK_BLEND_OP_MIN;
    case 4:  return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

static uint64_t make_pipe_key(const psp_draw_state *st, float out_blend_const[4]) {
    out_blend_const[0] = 0.0f;
    out_blend_const[1] = 0.0f;
    out_blend_const[2] = 0.0f;
    out_blend_const[3] = 1.0f;

    int have_z = (st->zaddr != 0 && st->zbw > 0);
    uint32_t ztest = 0, zwrite = 0, zfunc = VK_COMPARE_OP_ALWAYS;
    uint32_t blend_en = 0, src_f = VK_BLEND_FACTOR_ONE, dst_f = VK_BLEND_FACTOR_ZERO, b_op = VK_BLEND_OP_ADD;
    uint32_t write_mask = 0xFu;

    if (st->clear) {
        ztest = (st->clear_depth && have_z) ? 1u : 0u;
        zwrite = ztest;
        zfunc = VK_COMPARE_OP_ALWAYS;
        write_mask = (st->clear_color ? 7u : 0u) | (st->clear_alpha ? 8u : 0u);
    } else {
        if (st->ztest && have_z) {
            ztest = 1u;
            zwrite = st->zwrite ? 1u : 0u;
            zfunc = (uint32_t)ZFUNC_MAP[st->zfunc & 7];
        }
        if (st->blend) {
            blend_en = 1u;
            int src_const = 0, dst_const = 0;
            src_f = (uint32_t)map_blend_factor(st->blend_src, 1, st->blend_sfix, &src_const);
            dst_f = (uint32_t)map_blend_factor(st->blend_dst, 0, st->blend_dfix, &dst_const);
            b_op  = (uint32_t)map_blend_op(st->blend_op);
            if (src_const) {
                out_blend_const[0] = (float)(st->blend_sfix & 0xFFu) / 255.0f;
                out_blend_const[1] = (float)((st->blend_sfix >> 8) & 0xFFu) / 255.0f;
                out_blend_const[2] = (float)((st->blend_sfix >> 16) & 0xFFu) / 255.0f;
            } else if (dst_const) {
                out_blend_const[0] = (float)(st->blend_dfix & 0xFFu) / 255.0f;
                out_blend_const[1] = (float)((st->blend_dfix >> 8) & 0xFFu) / 255.0f;
                out_blend_const[2] = (float)((st->blend_dfix >> 16) & 0xFFu) / 255.0f;
            }
        }
    }

    return (uint64_t)ztest |
           ((uint64_t)zwrite << 1) |
           ((uint64_t)zfunc << 2) |
           ((uint64_t)blend_en << 6) |
           ((uint64_t)src_f << 8) |
           ((uint64_t)dst_f << 14) |
           ((uint64_t)b_op << 20) |
           ((uint64_t)write_mask << 24);
}

static VkPipeline get_pipeline(uint64_t key) {
    for (int i = 0; i < g_num_pipelines; i++) {
        if (g_pipelines[i].key == key) return g_pipelines[i].pipeline;
    }

    uint32_t ztest      = (uint32_t)(key & 1u);
    uint32_t zwrite     = (uint32_t)((key >> 1) & 1u);
    VkCompareOp zfunc   = (VkCompareOp)((key >> 2) & 0xFu);
    uint32_t blend_en   = (uint32_t)((key >> 6) & 1u);
    VkBlendFactor src_f = (VkBlendFactor)((key >> 8) & 0x3Fu);
    VkBlendFactor dst_f = (VkBlendFactor)((key >> 14) & 0x3Fu);
    VkBlendOp b_op      = (VkBlendOp)((key >> 20) & 0xFu);
    VkColorComponentFlags write_mask = (VkColorComponentFlags)((key >> 24) & 0xFu);

    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = g_vert_mod,
            .pName = "main"
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = g_frag_mod,
            .pName = "main"
        }
    };

    VkVertexInputBindingDescription bind = {
        .binding = 0,
        .stride = sizeof(vk_vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX
    };

    VkVertexInputAttributeDescription attrs[3] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(vk_vertex, x) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R8G8B8A8_UNORM,   .offset = offsetof(vk_vertex, rgba) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,    .offset = offsetof(vk_vertex, u) }
    };

    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &bind,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = attrs
    };

    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
    };

    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1
    };

    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_CLOCKWISE,
        .lineWidth = 1.0f
    };

    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
    };

    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = ztest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = zwrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = zfunc
    };

    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = blend_en ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = src_f,
        .dstColorBlendFactor = dst_f,
        .colorBlendOp = b_op,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = write_mask
    };

    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba
    };

    VkDynamicState dyn_states[3] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS
    };
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = dyn_states
    };

    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vp,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &ds,
        .pColorBlendState = &cb,
        .pDynamicState = &dyn,
        .layout = g_pipe_layout,
        .renderPass = g_render_pass,
        .subpass = 0
    };

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(g_dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe) != VK_SUCCESS)
        return VK_NULL_HANDLE;

    if (g_num_pipelines < MAX_PIPELINES) {
        g_pipelines[g_num_pipelines++] = (vk_pipe_entry){ key, pipe };
    }
    return pipe;
}

/* ---- Initialization ------------------------------------------------------ */

/* ---- Start-up report ------------------------------------------------------
 * Every step of the start-up goes through psp_report with its VkResult, so a machine where
 * Vulkan does not start can say why (the host writes the report to <data>/logs/renderer.log). */
static const char *vk_res_name(int r) {
    switch (r) {
    case 0: return "VK_SUCCESS";
    case 1: return "VK_NOT_READY";
    case 2: return "VK_TIMEOUT";
    case 5: return "VK_INCOMPLETE";
    case -1: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case -2: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case -3: return "VK_ERROR_INITIALIZATION_FAILED";
    case -4: return "VK_ERROR_DEVICE_LOST";
    case -5: return "VK_ERROR_MEMORY_MAP_FAILED";
    case -6: return "VK_ERROR_LAYER_NOT_PRESENT";
    case -7: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case -8: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case -9: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case -10: return "VK_ERROR_TOO_MANY_OBJECTS";
    case -11: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    default: return "unknown VkResult";
    }
}

static const char *g_step = "start";

/* The libraries of this process that matter for a failed start (loader, driver, layers, the
 * Steam/Gamescope injection): the paths in /proc/self/maps, each once. */
static void vk_report_libs(const char *stage) {
#if defined(__linux__)
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return;
    static const char *keys[] = { "vulkan", "VkLayer", "vulkan_", "gameoverlay", "steam", "Steam", "libdrm",
                                  "LLVM", "libstdc++", "libSDL", "nvidia", "mesa", "radeon", "amdgpu", "libz.so", "libzstd", "libelf" };
    char seen[48][512];
    int ns = 0;
    char line[1024];
    psp_report("vulkan: libraries in the process (%s):\n", stage);
    while (fgets(line, sizeof line, f)) {
        char *p = strchr(line, '/');
        if (!p) continue;
        size_t n = strlen(p);
        while (n && (p[n - 1] == '\n' || p[n - 1] == ' ')) p[--n] = 0;
        if (strstr(p, " (deleted)")) continue;
        int hit = 0;
        for (size_t k = 0; k < sizeof keys / sizeof *keys && !hit; k++) hit = strstr(p, keys[k]) != NULL;
        if (!hit || ns >= 48) continue;
        int dup = 0;
        for (int i = 0; i < ns && !dup; i++) dup = !strcmp(seen[i], p);
        if (dup) continue;
        snprintf(seen[ns++], sizeof seen[0], "%s", p);
        psp_report("  %s\n", p);
    }
    fclose(f);
#else
    (void)stage;
#endif
}

#include "vk_present_impl.h"

static void vk_report_instance(void) {
    uint32_t ver = 0;
    PFN_vkVoidFunction pf = vkGetInstanceProcAddr(NULL, "vkEnumerateInstanceVersion");
    if (pf) {
        int r = ((int (VKAPI_PTR *)(uint32_t *))pf)(&ver);
        psp_report("vulkan: vkEnumerateInstanceVersion -> %s, instance version %u.%u.%u\n", vk_res_name(r),
                   ver >> 22, (ver >> 12) & 0x3ff, ver & 0xfff);
    } else {
        psp_report("vulkan: vkEnumerateInstanceVersion not provided (Vulkan 1.0 loader)\n");
    }
    uint32_t nl = 0;
    int r = vkEnumerateInstanceLayerProperties(&nl, NULL);
    psp_report("vulkan: vkEnumerateInstanceLayerProperties -> %s, %u layer(s)\n", vk_res_name(r), nl);
    if (r == VK_SUCCESS && nl) {
        VkLayerProperties lp[64];
        if (nl > 64) nl = 64;
        r = vkEnumerateInstanceLayerProperties(&nl, lp);
        for (uint32_t i = 0; r >= 0 && i < nl; i++)
            psp_report("  layer %s (spec %u.%u.%u, impl %u)\n", lp[i].layerName, lp[i].specVersion >> 22,
                       (lp[i].specVersion >> 12) & 0x3ff, lp[i].specVersion & 0xfff, lp[i].implementationVersion);
    }
    uint32_t ne = 0;
    r = vkEnumerateInstanceExtensionProperties(NULL, &ne, NULL);
    psp_report("vulkan: vkEnumerateInstanceExtensionProperties -> %s, %u extension(s)\n", vk_res_name(r), ne);
    if (r == VK_SUCCESS && ne) {
        VkExtensionProperties ep[128];
        if (ne > 128) ne = 128;
        r = vkEnumerateInstanceExtensionProperties(NULL, &ne, ep);
        char names[4096];
        size_t o = 0;
        names[0] = 0;
        for (uint32_t i = 0; r >= 0 && i < ne && o < sizeof names - 300; i++)
            o += (size_t)snprintf(names + o, sizeof names - o, "%s%s", i ? " " : "", ep[i].extensionName);
        psp_report("  extensions: %s\n", names);
    }
    if (!g_direct_req)
        psp_report("vulkan: instance extensions requested: none; surface/swapchain: not used (the renderer draws "
                   "offscreen and SDL presents the frame)\n");
}

static int vk_init_inner(void);

static int vk_init(int width, int height) {
    (void)width;
    (void)height;
    if (g_vk_inited) return 0;
    psp_report("vulkan: start\n");
    draw_trace_init();
    psp_report("vulkan: start\n");
    g_direct_req = psp_window_vk_flagged() && dp_policy();
    psp_report("vulkan: present path asked for: %s\n", g_direct_req ? "direct (swapchain on the window)" : "copy (frame read back, drawn by SDL)");
#if !defined(_WIN32)
    /* This renderer draws offscreen and never presents through Vulkan, so the implicit layers that
     * hook presentation (the Gamescope WSI layer of the Steam Deck's Game Mode, Steam's overlay and
     * pipeline-cache layers) have nothing to do here, and a failure inside one of them kills the
     * whole process (the Gamescope layer asserts on any driver error). Keep them off for this
     * instance; EMOTIONALSENSE_VK_LAYERS=1 leaves the environment as it is. */
    {
        const char *keep = getenv("EMOTIONALSENSE_VK_LAYERS");
        if (g_direct_req) {
            psp_report("vulkan: implicit layers left as the environment has them (direct present)\n");
        } else if (keep && *keep && strcmp(keep, "0")) {
            psp_report("vulkan: implicit layers left as the environment has them (EMOTIONALSENSE_VK_LAYERS)\n");
        } else {
            setenv("DISABLE_GAMESCOPE_WSI", "1", 1);
            unsetenv("ENABLE_GAMESCOPE_WSI");
            setenv("DISABLE_VK_LAYER_VALVE_steam_overlay_1", "1", 1);
            setenv("DISABLE_VK_LAYER_VALVE_steam_fossilize_1", "1", 1);
            unsetenv("ENABLE_VK_LAYER_VALVE_steam_overlay_1");
            unsetenv("ENABLE_VK_LAYER_VALVE_steam_fossilize_1");
            psp_report("vulkan: implicit layers disabled for this instance (offscreen renderer: Gamescope WSI, "
                       "Steam overlay and fossilize layers)\n");
        }
    }
#endif
    vk_report_instance();
    int r = vk_init_inner();
    if (r != 0) {
        psp_report("vulkan: FAILED in step '%s'\n", g_step);
        if (strcmp(g_step, "vkCreateInstance")) vk_report_libs("after the failure");
    } else {
        psp_report("vulkan: started\n");
    }
    /* The window is waiting to hear whether the swapchain path exists (window.c). */
    if (psp_window_vk_flagged()) psp_window_direct_state(r == 0 && g_direct_live ? 1 : -1);
    return r;
}

static int vk_init_inner(void) {
    g_step = "vkCreateInstance";
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "emotionalsense",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "psprecomp",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_0
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    /* The direct present needs the window system's surface extensions on the instance. */
    const char *dp_exts[16];
    unsigned dp_next = 16;
    if (g_direct_req) {
        if (psp_window_vk_extensions(dp_exts, &dp_next) != 0 || dp_next == 0) {
            psp_report("vulkan: direct present: the window gave no instance extensions (%s)\n", psp_window_vk_error());
            g_direct_req = 0;
        } else {
            ici.enabledExtensionCount = dp_next;
            ici.ppEnabledExtensionNames = dp_exts;
            for (unsigned i = 0; i < dp_next; i++) psp_report("vulkan: instance extension %s\n", dp_exts[i]);
        }
    }
    {
        int r = vkCreateInstance(&ici, NULL, &g_inst);
        if (r != VK_SUCCESS && g_direct_req) {
            psp_report("vulkan: vkCreateInstance with the surface extensions -> %s (%d); trying without\n", vk_res_name(r), r);
            g_direct_req = 0;
            ici.enabledExtensionCount = 0;
            ici.ppEnabledExtensionNames = NULL;
            r = vkCreateInstance(&ici, NULL, &g_inst);
        }
        psp_report("vulkan: vkCreateInstance -> %s (%d)\n", vk_res_name(r), r);
        vk_report_libs("after vkCreateInstance");
        if (r != VK_SUCCESS) {
            g_vk_failed = 1;
            return -1;
        }
    }

    g_step = "vkEnumeratePhysicalDevices";
    uint32_t dev_count = 0;
    {
        int r = vkEnumeratePhysicalDevices(g_inst, &dev_count, NULL);
        psp_report("vulkan: vkEnumeratePhysicalDevices -> %s (%d), %u device(s)\n", vk_res_name(r), r, dev_count);
        if (r != VK_SUCCESS) { g_vk_failed = 1; return -1; }
    }
    if (dev_count == 0) { g_vk_failed = 1; return -1; }
    VkPhysicalDevice devs[16];
    if (dev_count > 16) dev_count = 16;
    {
        int r = vkEnumeratePhysicalDevices(g_inst, &dev_count, devs);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
            psp_report("vulkan: vkEnumeratePhysicalDevices (list) -> %s (%d)\n", vk_res_name(r), r);
            g_vk_failed = 1;
            return -1;
        }
    }

    g_phys = devs[0];
    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        psp_report("vulkan: device %u: %s (vendor 0x%04x, device 0x%04x, type %d, api %u.%u.%u, driver 0x%x)\n", i,
                   props.deviceName, props.vendorID, props.deviceID, (int)props.deviceType, props.apiVersion >> 22,
                   (props.apiVersion >> 12) & 0x3ff, props.apiVersion & 0xfff, props.driverVersion);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            g_phys = devs[i];
            break;
        }
    }

VkPhysicalDeviceProperties chosen_props;
    vkGetPhysicalDeviceProperties(g_phys, &chosen_props);
    vkGetPhysicalDeviceMemoryProperties(g_phys, &g_mem_props);
    psp_report("vulkan: memory types (%u):\n", g_mem_props.memoryTypeCount);
    for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = g_mem_props.memoryTypes[i].propertyFlags;
        psp_report("  type %u heap %u flags 0x%x:%s%s%s%s\n", i, g_mem_props.memoryTypes[i].heapIndex, f,
                   f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? " DEVICE_LOCAL" : "",
                   f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ? " HOST_VISIBLE" : "",
                   f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ? " HOST_COHERENT" : "",
                   f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? " HOST_CACHED" : "");
    }

    VkPhysicalDeviceFeatures avail_feats;
    vkGetPhysicalDeviceFeatures(g_phys, &avail_feats);
    g_precise_query = avail_feats.occlusionQueryPrecise ? 1 : 0;
    {   /* compressed pack files (round 41g): BC7 on desktop GPUs, ASTC on phones; EMOTIONALSENSE_TEX_COMPRESSED=0 refuses both */
        const char *tc = getenv("EMOTIONALSENSE_TEX_COMPRESSED");
        const int on = !(tc && tc[0] == '0');
        g_gpu_bc7 = on && avail_feats.textureCompressionBC ? 1 : 0;
        g_gpu_astc = on && avail_feats.textureCompressionASTC_LDR ? 1 : 0;
        psp_report("vulkan: compressed textures: BC7 %s, ASTC 4x4 %s\n", g_gpu_bc7 ? "yes" : "no", g_gpu_astc ? "yes" : "no");
    }

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qcount, NULL);
    VkQueueFamilyProperties qprops[32];
    if (qcount > 32) qcount = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qcount, qprops);
    g_qfam = 0;
    {   /* timestamp period (VkPhysicalDeviceLimits::timestampPeriod, byte 424 of the limits) */
        float per = 0.f;
        memcpy(&per, (const char *)chosen_props._limits_and_sparse + 424, sizeof per);
        g_ts_period = per;
    }
    /* The direct present wants a graphics family that can present to the window's surface (a
     * throw-away surface answers that); and the device must have VK_KHR_swapchain. */
    const char *dev_exts[3] = { "VK_KHR_swapchain", "VK_KHR_present_id", "VK_KHR_present_wait" };
    #ifdef __ANDROID__
#define AUTO_PW 0           /* not tried on a phone's compositor */
#else
#define AUTO_PW (psp_render_high_fps > 0)
#endif
    int want_pw = 0;
    uint32_t dev_next = 0;
    if (g_direct_req) {
        uint64_t ts = 0;
        int fam = -1;
        if (psp_window_vk_surface(g_inst, &ts) != 0 || !ts) {
            psp_report("vulkan: direct present: no surface from the window (%s)\n", psp_window_vk_error());
        } else {
            VkSurfaceKHR tsurf = (VkSurfaceKHR)(uintptr_t)ts;
            for (uint32_t i = 0; i < qcount && fam < 0; i++) {
                VkBool32 can = VK_FALSE;
                if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                    vkGetPhysicalDeviceSurfaceSupportKHR(g_phys, i, tsurf, &can) == VK_SUCCESS && can) fam = (int)i;
            }
            vkDestroySurfaceKHR(g_inst, tsurf, NULL);
        }
        uint32_t ne = 0;
        int has_sc = 0;
        vkEnumerateDeviceExtensionProperties(g_phys, NULL, &ne, NULL);
        if (ne) {
            VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne, sizeof *ep);
            if (ep) {
                vkEnumerateDeviceExtensionProperties(g_phys, NULL, &ne, ep);
                int pid = 0, pwt = 0;
                for (uint32_t i = 0; i < ne; i++) {
                    if (!strcmp(ep[i].extensionName, "VK_KHR_swapchain")) has_sc = 1;
                    if (!strcmp(ep[i].extensionName, "VK_KHR_present_id")) pid = 1;
                    if (!strcmp(ep[i].extensionName, "VK_KHR_present_wait")) pwt = 1;
                }
                const char *pe = getenv("EMOTIONALSENSE_PRESENT_WAIT");     /* diagnostic: times the screen's own presentations */
                want_pw = pid && pwt && (pe && *pe ? *pe == '1' : AUTO_PW);   /* high fps uses it for the display clock (round 42e) */
                g_pw_avail = pid && pwt;
                free(ep);
            }
        }
        if (fam >= 0 && has_sc) {
            g_qfam = (uint32_t)fam;
            dev_next = 1;
            g_direct_ok = 1;
        } else {
            psp_report("vulkan: direct present: not possible on this device (present-capable graphics family: %s, VK_KHR_swapchain: %s)\n",
                       fam >= 0 ? "yes" : "no", has_sc ? "yes" : "no");
        }
    }
    if (!g_direct_ok) {
        for (uint32_t i = 0; i < qcount; i++) {
            if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                g_qfam = i;
                break;
            }
        }
    }

    g_ts_bits = (g_ts_period > 0.0 && g_qfam < qcount) ? qprops[g_qfam].timestampValidBits : 0;
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g_qfam,
        .queueCount = 1,
        .pQueuePriorities = &qprio
    };
    VkPhysicalDeviceFeatures req_feats = {
        .occlusionQueryPrecise = g_precise_query ? VK_TRUE : VK_FALSE,
        .textureCompressionBC = g_gpu_bc7 ? VK_TRUE : VK_FALSE,
        .textureCompressionASTC_LDR = g_gpu_astc ? VK_TRUE : VK_FALSE
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &dqci,
        .enabledExtensionCount = dev_next,
        .ppEnabledExtensionNames = dev_exts,
        .pEnabledFeatures = &req_feats
    };
    VkPhysicalDevicePresentWaitFeaturesKHR pwf = { .sType = (VkStructureType)VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR, .presentWait = VK_TRUE };
    VkPhysicalDevicePresentIdFeaturesKHR pif = { .sType = (VkStructureType)VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR, .pNext = &pwf, .presentId = VK_TRUE };
    if (want_pw && g_direct_ok) { dci.enabledExtensionCount = 3; dci.pNext = &pif; }
    g_step = "vkCreateDevice";
    {
        int r = vkCreateDevice(g_phys, &dci, NULL, &g_dev);
        psp_report("vulkan: vkCreateDevice -> %s (%d), queue family %u\n", vk_res_name(r), r, g_qfam);
        if (r == VK_SUCCESS && want_pw && g_direct_ok) g_pw_ok = 1;
        if (r != VK_SUCCESS) {
            g_vk_failed = 1;
            return -1;
        }
    }
    g_step = "resources (command pool, images, buffers, pipelines)";
    vkGetDeviceQueue(g_dev, g_qfam, 0, &g_queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g_qfam
    };
    if (vkCreateCommandPool(g_dev, &cpci, NULL, &g_cmd_pool) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    if (vkAllocateCommandBuffers(g_dev, &cbai, &g_cmd) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(g_dev, &fci, NULL, &g_fence) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_OCCLUSION,
        .queryCount = 1
    };
    vkCreateQueryPool(g_dev, &qpci, NULL, &g_query_pool);
    /* The pixel count (an occlusion query around the batch's draws) is diagnostics only. On Adreno an
     * active occlusion query is a known reason for the driver to render to system memory instead of
     * on-chip tiles; Android leaves it off. EMOTIONALSENSE_VK_PIXEL_QUERY=0|1 overrides. */
    {
        const char *hl = getenv("EMOTIONALSENSE_VK_HW_LINEAR");
        if (hl && hl[0]) g_hw_linear = hl[0] != '0';
        const char *pq = getenv("EMOTIONALSENSE_VK_PIXEL_QUERY");
#ifdef __ANDROID__
        g_pixel_query = pq && *pq ? *pq != '0' : 0;
#else
        g_pixel_query = pq && *pq ? *pq != '0' : 1;
#endif
    }

    /* Attachments */
    g_scale = psp_render_scale < 1 ? 1 : psp_render_scale > 8 ? 8 : psp_render_scale;
    g_aa = (psp_render_aa == 2 || psp_render_aa == 4) && g_scale % psp_render_aa == 0 ? psp_render_aa : 1;
    g_vw = FB_W * g_scale; g_vh = FB_H * g_scale; g_fx = g_fy = (float)g_scale;
    if (psp_render_native_w > 0 && psp_render_native_h > 0 && g_direct_ok) {
        g_vw = psp_render_native_w > FB_W * 8 ? FB_W * 8 : psp_render_native_w < FB_W ? FB_W : psp_render_native_w;
        g_vh = psp_render_native_h > FB_H * 8 ? FB_H * 8 : psp_render_native_h < FB_H ? FB_H : psp_render_native_h;
        g_fx = (float)g_vw / (float)FB_W; g_fy = (float)g_vh / (float)FB_H;
        g_scale = (g_vw + FB_W - 1) / FB_W > (g_vh + FB_H - 1) / FB_H ? (g_vw + FB_W - 1) / FB_W : (g_vh + FB_H - 1) / FB_H;
        g_aa = 1;
        psp_report("vulkan: native resolution, the frame is %dx%d (%.3fx)\n", g_vw, g_vh, (double)g_fy);
    }
    /* Before the first frame: a decode in the middle of a song starves the
     * audio ring, which is measured, not theoretical. */
    pack_scan();
    if (create_image((uint32_t)VW, (uint32_t)VH, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_color_img, &g_color_mem, &g_color_view) != 0 ||
        create_image((uint32_t)VW, (uint32_t)VH, VK_FORMAT_D16_UNORM,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT, &g_depth_img, &g_depth_mem, &g_depth_view) != 0) {
        g_vk_failed = 1;
        return -1;
    }

    if (g_direct_ok) {
        if (dp_init_resources() != 0) {
            psp_report("vulkan: direct present: its resources could not be created; using the copy path\n");
            g_direct_ok = 0;
        } else {
            g_resident = 1;      /* the frame stays on the GPU: no staging upload, no write-back to guest VRAM */
            psp_report("vulkan: direct present ready (frame resident on the GPU, %dx%d)\n", VW, VH);
        }
    }

    /* RenderPass */
    VkAttachmentDescription atts[2] = {
        {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        },
        {
            .format = VK_FORMAT_D16_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        }
    };
    VkAttachmentReference col_ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference dep_ref = { .attachment = 1, .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &col_ref,
        .pDepthStencilAttachment = &dep_ref
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = atts,
        .subpassCount = 1,
        .pSubpasses = &subpass
    };
    if (vkCreateRenderPass(g_dev, &rpci, NULL, &g_render_pass) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkImageView fb_views[2] = { g_color_view, g_depth_view };
    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = g_render_pass,
        .attachmentCount = 2,
        .pAttachments = fb_views,
        .width = (uint32_t)VW,
        .height = (uint32_t)VH,
        .layers = 1
    };
    if (vkCreateFramebuffer(g_dev, &fbci, NULL, &g_framebuffer) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    /* Buffers */
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    /* Frames in flight need the frame to stay on the GPU and no CPU read of it: direct present only.
     * EMOTIONALSENSE_VK_INFLIGHT=0 turns it off (the old wait per batch), =N sets the slots (2..3). */
    g_nfl = 1;
    g_inflight = 0;
    if (g_direct_ok && RESIDENT) {
        const char *fe = getenv("EMOTIONALSENSE_VK_INFLIGHT");
        int n = fe && *fe ? atoi(fe) : MAX_FL;
        if (n >= 2) { g_nfl = n > MAX_FL ? MAX_FL : n; g_inflight = 1; g_tex_cap = 12u * 1024u * 1024u; }
    }
    g_fl_cmd[0] = g_cmd; g_fl_fence[0] = g_fence; g_fl_query[0] = g_query_pool;
    for (int k = 1; k < g_nfl; k++) {
        VkCommandBufferAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkQueryPoolCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                     .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 1 };
        if (vkAllocateCommandBuffers(g_dev, &ai, &g_fl_cmd[k]) != VK_SUCCESS ||
            vkCreateFence(g_dev, &fi, NULL, &g_fl_fence[k]) != VK_SUCCESS) {
            g_vk_failed = 1;
            return -1;
        }
        vkCreateQueryPool(g_dev, &qi, NULL, &g_fl_query[k]);
    }
    g_seq = g_done_seq = 0;
    g_cur = 1 % g_nfl;
    for (int k = 0; k < g_nfl; k++) g_fl_ts[k] = ts_pool(3);
    psp_report("vulkan: timestamps: %u valid bits, %.2f ns per tick%s\n", g_ts_bits, g_ts_period, g_ts_bits ? "" : " (unusable)");
    if (create_buffer("fb", (uint32_t)(VW * VH) * 4u,
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      host_props, 1, &g_fb_staging_buf, &g_fb_staging_mem, (void **)&g_fb_staging_ptr,
                      &g_fb_coh, &g_fb_alloc) != 0 ||
        create_buffer("z", (uint32_t)(VW * VH) * 2u,
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      host_props, 1, &g_zb_staging_buf, &g_zb_staging_mem, (void **)&g_zb_staging_ptr,
                      &g_zb_coh, &g_zb_alloc) != 0 ||
        create_buffer("vbo", (VkDeviceSize)g_nfl * MAX_VBO_VERTS * sizeof(vk_vertex),
                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      host_props, 0, &g_vbo_buf, &g_vbo_mem, (void **)&g_vbo_map, &g_vbo_coh, NULL) != 0 ||
        create_buffer("tex", (VkDeviceSize)g_nfl * g_tex_cap,
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      host_props, 0, &g_tex_staging_buf, &g_tex_staging_mem, (void **)&g_tex_map,
                      &g_tex_coh, NULL) != 0) {
        g_vk_failed = 1;
        return -1;
    }
    g_vbo_ptr = g_vbo_map + (size_t)g_cur * MAX_VBO_VERTS;
    g_tex_staging_ptr = g_tex_map + (size_t)g_cur * g_tex_cap;

    g_fb_nslots = 1;
    if (!RESIDENT) {
        int ok = create_buffer("fb2", (uint32_t)(VW * VH) * 4u,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               host_props, 1, &g_fbs[1].buf, &g_fbs[1].mem, (void **)&g_fbs[1].ptr,
                               &g_fbs[1].coh, &g_fbs[1].alloc) == 0;
        if (ok) g_fb_nslots = 2;
        else psp_report("vulkan: second framebuffer staging not available, uploads are not skipped across targets\n");
    }

    /* Sampler & Descriptors */
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,   /* only pack textures with levels (F_MIPS) ever look at a level above 0 */
        .maxLod = 1000.0f,   /* VK_LOD_CLAMP_NONE */
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,   /* texelFetch ignores it; F_MIPS draws clamp in the shader */
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT
    };
    if (vkCreateSampler(g_dev, &sci, NULL, &g_sampler) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    /* repeat: the shader clamps the coordinate itself when the GE asks for clamp */
    sci.addressModeU = sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (vkCreateSampler(g_dev, &sci, NULL, &g_sampler_linear) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkDescriptorSetLayoutBinding dslb = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &dslb
    };
    if (vkCreateDescriptorSetLayout(g_dev, &dslci, NULL, &g_desc_layout) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = MAX_TEX_CACHE * 2
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MAX_TEX_CACHE * 2,
        .poolSizeCount = 1,
        .pPoolSizes = &dps
    };
    if (vkCreateDescriptorPool(g_dev, &dpci, NULL, &g_desc_pool) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(vk_push_constants)
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &g_desc_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr
    };
    if (vkCreatePipelineLayout(g_dev, &plci, NULL, &g_pipe_layout) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    /* Shaders */
    VkShaderModuleCreateInfo vsmci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(g_vk_vert_spv),
        .pCode = g_vk_vert_spv
    };
    VkShaderModuleCreateInfo fsmci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(g_vk_frag_spv),
        .pCode = g_vk_frag_spv
    };
    if (vkCreateShaderModule(g_dev, &vsmci, NULL, &g_vert_mod) != VK_SUCCESS ||
        vkCreateShaderModule(g_dev, &fsmci, NULL, &g_frag_mod) != VK_SUCCESS) {
        g_vk_failed = 1;
        return -1;
    }

    g_dummy_white_slot = queue_solid_texture(0, 0xFFFFFFFFu);
    g_dummy_magenta_slot = queue_solid_texture(1, 0xFFFF00FFu);

    if (RESIDENT) {
        /* A resident target is never re-uploaded, so it enters the render
         * pass in COLOR_ATTACHMENT_OPTIMAL from the first frame on. */
        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        vkResetCommandBuffer(g_cmd, 0);
        vkBeginCommandBuffer(g_cmd, &cbbi);
        VkImageMemoryBarrier b[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = g_color_img,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = g_depth_img,
                .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 }
            }
        };
        vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                             0, 0, NULL, 0, NULL, 2, b);
        vkEndCommandBuffer(g_cmd);
        vkResetFences(g_dev, 1, &g_fence);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &g_cmd
        };
        qsubmit(&si, g_fence);
        vkWaitForFences(g_dev, 1, &g_fence, VK_TRUE, UINT64_MAX);
    }

    g_fbs[0].stg.valid = g_fbs[1].stg.valid = g_stg_z.valid = 0;
    if (psp_render_high_fps > 0 && psp_render_high_fps_auto && dp_ahead_max() >= 0 && !g_pw_ok) {
        psp_render_high_fps = psp_render_high_fps_effects = 0;
        psp_report("vulkan: high fps off (auto: the driver has no present_wait, and without it the extra frames can halve the game's speed here)\n");
    }
    if (psp_render_high_fps) {
        if (!g_direct_ok || !RESIDENT)
            psp_report("vulkan: high fps needs the direct present (a Vulkan window, no EMOTIONALSENSE_VK_PRESENT=copy); it stays off\n");
        else if (xf_init() != 0)
            psp_report("vulkan: high fps: its images or buffers could not be created; it stays off\n");
        else {
            g_xj_on = 1;
            psp_report("vulkan: high fps on (%s)\n", g_xj_generic ? "the lane and what moves steadily" : "the lane");
        }
    }
    g_vk_inited = 1;
    if (g_direct_ok) __atomic_store_n(&g_direct_live, 1, __ATOMIC_RELEASE);
    psp_report("render: Vulkan backend initialized on %s\n", chosen_props.deviceName);
    return 0;
}

/* Gives the GPU everything back (the device, the instance, every object): the game may be unloaded afterwards. */
static void vk_shutdown(void) {
    free(g_bga.cur); free(g_bga.prev); g_bga.cur = g_bga.prev = NULL; g_bga.valid = 0;
    free(g_aa_px); g_aa_px = NULL;
    free(g_rs); g_rs = NULL;
    if (!g_vk_inited) return;
    vk_flush();
    dp_shutdown();
    pthread_mutex_lock(&g_q_lock);
    vkDeviceWaitIdle(g_dev);
    pthread_mutex_unlock(&g_q_lock);
    g_aux_stop = 1;
    pthread_mutex_lock(&g_td.m); pthread_cond_broadcast(&g_td.go); pthread_mutex_unlock(&g_td.m);
    pthread_mutex_lock(&g_up_m); pthread_cond_broadcast(&g_up_cv); pthread_mutex_unlock(&g_up_m);
    for (int i = 0; i < g_aux_n; i++) pthread_join(g_aux[i], NULL);
    g_aux_n = 0;
    for (int i = 0; i < 2; i++) { free(g_xj[i].v); free(g_xj[i].pv); free(g_xj[i].c); free(g_xj[i].u); memset(&g_xj[i], 0, sizeof g_xj[i]); }
    free(g_ov_blk); free(g_ov_wht); free(g_ov_prev); g_ov_blk = g_ov_wht = g_ov_prev = NULL;
    const size_t left = vt_destroy_all(g_dev);
    vkDestroyDevice(g_dev, NULL);
    vkDestroyInstance(g_inst, NULL);
    psp_log("vulkan: shut down (%zu objects were still alive)\n", left);
    g_dev = NULL; g_inst = NULL;
    memset(&g_vfsr, 0, sizeof g_vfsr);     /* its objects went with the others */
    g_vk_inited = 0;
}

/* ---- Flushing a batch to GPU --------------------------------------------- */

static void vk_flush(void) {
    if (!g_vk_inited || g_num_cmds == 0 || !g_fb_addr || !g_fb_stride) {
        g_num_cmds = 0;
        g_vbo_count = 0;
        /* Without draw commands their uploads are never submitted; keeping them leaves g_tex_staging_off past
         * g_tex_cap after the next check, and a later (large) upload writes past the staging slot. resolve_texture()
         * already committed each slot's identity before queuing the upload, though: invalidate it too, or a later
         * draw matching that identity gets a false cache hit on a slot whose pixels were never actually written. */
        for (int i = 0; i < g_num_tex_uploads; i++)
            g_tex_cache[g_tex_uploads[i].tex_slot].tex_addr = 0xFFFFFFFFu;
        g_num_tex_uploads = 0;
        g_tex_staging_off = 0;
        g_batch_has_z = 0;
        g_batch_zwrite = 0;
        g_batch_zaddr = 0;
        g_batch_zbw = 0;
        g_batch_id++;
        g_dirty_x0 = FB_W; g_dirty_y0 = FB_H;
        g_dirty_x1 = 0;    g_dirty_y1 = 0;
        return;
    }

    /* 1. Upload the guest framebuffer region this batch touches. At N > 1 the
     * target is the only copy of the frame: guest VRAM is never read back
     * (G0 measured zero guest reads of it) and never written to, so the
     * scaled image simply persists between batches and the guest's two
     * framebuffers both map to it. */
    int dx0 = g_dirty_x0, dy0 = g_dirty_y0, dx1 = g_dirty_x1, dy1 = g_dirty_y1;
    if (dx0 < 0) dx0 = 0;
    if (dy0 < 0) dy0 = 0;
    if (dx1 > FB_W) dx1 = FB_W;
    if (dy1 > FB_H) dy1 = FB_H;
    if (dx0 >= dx1 || dy0 >= dy1) { dx0 = dy0 = dx1 = dy1 = 0; }
    int skip_fb = 0, skip_z = 0;
    if (g_upload_skip < 0) {
        const char *e = getenv("EMOTIONALSENSE_UPLOAD_SKIP");
        g_upload_skip = !(e && e[0] == '0');
        e = getenv("EMOTIONALSENSE_UPLOAD_CHECK");
        g_upload_check = e && e[0] && e[0] != '0';
    }
    /* Pick the staging slot: the one that already holds this target, else the least recently used. */
    fb_slot *F = &g_fbs[0];
    if (!RESIDENT && g_fb_nslots > 1) {
        int hit = -1;
        if (g_upload_skip && g_fb_fmt == 3 && dx0 < dx1)
            for (int i = 0; i < g_fb_nslots; i++)
                if (stg_can_skip(&g_fbs[i].stg, g_fb_addr, g_fb_stride, 4, dx0, dy0, dx1, dy1)) { hit = i; break; }
        F = &g_fbs[hit >= 0 ? hit : (g_fbs[0].used <= g_fbs[1].used ? 0 : 1)];
        if (hit < 0) F->stg.valid = 0;
    }
    F->used = ++g_fb_clock;
    if (RESIDENT) {
        dx0 = dy0 = dx1 = dy1 = 0;
    } else if (g_fb_fmt == 3) {
        if (g_upload_skip && dx0 < dx1 && stg_can_skip(&F->stg, g_fb_addr, g_fb_stride, 4, dx0, dy0, dx1, dy1)) {
            skip_fb = 1;
            if (g_upload_check)
                stg_verify("fb", F->ptr, 4, g_fb_addr, g_fb_stride, 4, dx0, dy0, dx1, dy1);
        } else
        for (int y = dy0; y < dy1; y++) {
            uint32_t row_addr = g_fb_addr + (uint32_t)(y * (int)g_fb_stride + dx0) * 4u;
            const void *src = psp_mem_ptr(row_addr, (uint32_t)(dx1 - dx0) * 4u);
            if (src) {
                memcpy(F->ptr + y * FB_W + dx0, src, (size_t)(dx1 - dx0) * 4u);
            } else {
                for (int x = dx0; x < dx1; x++)
                    F->ptr[y * FB_W + x] = psp_read32(row_addr + (uint32_t)(x - dx0) * 4u);
            }
        }
    } else {
        for (int y = dy0; y < dy1; y++) {
            uint32_t row_addr = g_fb_addr + (uint32_t)(y * (int)g_fb_stride + dx0) * 2u;
            for (int x = dx0; x < dx1; x++)
                F->ptr[y * FB_W + x] = psp_color_expand(psp_read16(row_addr + (uint32_t)(x - dx0) * 2u), g_fb_fmt);
        }
    }

    /* 2. Upload current guest VRAM depth buffer if used */
    if (!RESIDENT && g_batch_has_z && g_batch_zaddr && g_batch_zbw > 0) {
        if (g_upload_skip > 0 && dx0 < dx1 &&
            stg_can_skip(&g_stg_z, g_batch_zaddr, (uint32_t)g_batch_zbw, 2, dx0, dy0, dx1, dy1)) {
            skip_z = 1;
            if (g_upload_check)
                stg_verify("z", g_zb_staging_ptr, 2, g_batch_zaddr, (uint32_t)g_batch_zbw, 2, dx0, dy0, dx1, dy1);
        } else
        for (int y = dy0; y < dy1; y++) {
            uint32_t row_addr = g_batch_zaddr + (uint32_t)(y * g_batch_zbw + dx0) * 2u;
            const void *src = psp_mem_ptr(row_addr, (uint32_t)(dx1 - dx0) * 2u);
            if (src) {
                memcpy(g_zb_staging_ptr + y * FB_W + dx0, src, (size_t)(dx1 - dx0) * 2u);
            } else {
                for (int x = dx0; x < dx1; x++)
                    g_zb_staging_ptr[y * FB_W + x] = psp_read16(row_addr + (uint32_t)(x - dx0) * 2u);
            }
        }
    }

    int have_rect = dx0 < dx1 && dy0 < dy1;
    if (have_rect) {
        VkDeviceSize fo = ((VkDeviceSize)dy0 * FB_W + dx0) * 4u, fe = ((VkDeviceSize)(dy1 - 1) * FB_W + dx1) * 4u;
        if (!skip_fb) sync_range(F->mem, F->alloc, F->coh, 0, fo, fe - fo);
        if (g_batch_has_z && !skip_z)
            sync_range(g_zb_staging_mem, g_zb_alloc, g_zb_coh, 0, fo / 2, (fe - fo) / 2);
    }
    if (psp_perf_on) {
        psp_perf_count(PSP_PERF_VK_FLUSH);
        if (dx0 == 0 && dy0 == 0 && dx1 == FB_W && dy1 == FB_H) psp_perf_count(PSP_PERF_VK_FULL);
        uint64_t px = have_rect ? (uint64_t)(dx1 - dx0) * (uint64_t)(dy1 - dy0) : 0;
        psp_perf_add(PSP_PERF_VK_UP_BYTES, (skip_fb ? 0 : px * (g_fb_fmt == 3 ? 4u : 2u)) +
                     (!RESIDENT && g_batch_has_z && !skip_z ? px * 2u : 0u));
        if (skip_fb) psp_perf_count(PSP_PERF_VK_UP_SKIP);
        if (skip_z) psp_perf_count(PSP_PERF_VK_UP_SKIP);
    }

    /* 3. Record command buffer (this submit's slot; g_cur was made free at the end of the last flush) */
    VkCommandBuffer cmd = g_fl_cmd[g_cur];
    VkQueryPool qpool = g_pixel_query ? g_fl_query[g_cur] : VK_NULL_HANDLE;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(cmd, &cbbi);
    VkQueryPool tsp = ts_on() ? g_fl_ts[g_cur] : NULL;
    if (tsp) {
        vkCmdResetQueryPool(cmd, tsp, 0, 3);
        ts_write(cmd, tsp, 0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    /* 3a. Upload any queued textures */
    if (g_num_tex_uploads > 0) {
        for (int i = 0; i < g_num_tex_uploads; i++) {
            vk_tex_entry *te = &g_tex_cache[g_tex_uploads[i].tex_slot];
            VkImageMemoryBarrier imb = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = te->image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32_t)(te->img_levels > 1 ? te->img_levels : 1), 0, 1 }
            };
            /* A batch submitted earlier may still sample this image: wait for its fragment shaders first. */
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &imb);

            /* the levels of a pack texture with mips follow each other in the staging data (see pack_make_mips) */
            VkBufferImageCopy bic[PACK_MIP_MAX];
            VkDeviceSize boff = (VkDeviceSize)g_cur * g_tex_cap + g_tex_uploads[i].staging_offset;
            const int nlev = te->img_levels > 1 && te->img_levels <= PACK_MIP_MAX ? te->img_levels : 1;
            for (int l = 0, lw = g_tex_uploads[i].w, lh = g_tex_uploads[i].h; l < nlev;
                 l++, lw = lw > 1 ? lw >> 1 : 1, lh = lh > 1 ? lh >> 1 : 1) {
                bic[l] = (VkBufferImageCopy){
                    .bufferOffset = boff,
                    .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)l, 0, 1 },
                    .imageExtent = { (uint32_t)lw, (uint32_t)lh, 1 }
                };
                boff += tex_img_bytes(lw, lh, te->img_fmt, 1);
            }
            if (te->img_src == VFSR_TAG)
                vfsr_record(cmd, bic[0].bufferOffset, te->image, te->uv_scale);
            else
                vkCmdCopyBufferToImage(cmd, g_tex_staging_buf, te->image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)nlev, bic);

            imb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            imb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            imb.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &imb);
            te->layout_ready = 1;
        }
    }

    /* 3b. Copy staging framebuffer (and depth buffer) into attachments. At
     * N > 1 the target is persistent (see step 1), so it is already in
     * COLOR_ATTACHMENT_OPTIMAL and the render pass loads it as is. */
    VkBufferImageCopy col_copy = {
        .bufferOffset = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 }
    };
    if (!RESIDENT) {
    VkImageMemoryBarrier pre_barriers[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = g_color_img,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = g_depth_img,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 }
        }
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, pre_barriers);

    vkCmdCopyBufferToImage(cmd, F->buf, g_color_img,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &col_copy);

    if (g_batch_has_z) {
        VkBufferImageCopy dep_copy = {
            .bufferOffset = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
            .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 }
        };
        vkCmdCopyBufferToImage(cmd, g_zb_staging_buf, g_depth_img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dep_copy);
    }

    VkImageMemoryBarrier to_att[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = g_color_img,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = g_depth_img,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 }
        }
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                         0, 0, NULL, 0, NULL, 2, to_att);
    }

    if (qpool) {
        vkCmdResetQueryPool(cmd, qpool, 0, 1);
    }

    if (RESIDENT) {
        /* The target persists between batches, and the previous batch (or the publish copy) may still be
         * running: its writes and reads of colour and depth come before this batch's. */
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
        };
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }

    /* 3c. RenderPass */
    if (tsp) ts_write(cmd, tsp, 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = g_render_pass,
        .framebuffer = g_framebuffer,
        .renderArea = { { 0, 0 }, { (uint32_t)VW, (uint32_t)VH } }
    };
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp = { 0.0f, 0.0f, (float)VW, (float)VH, 0.0f, 1.0f };
    vkCmdSetViewport(cmd, 0, 1, &vp);

    VkDeviceSize vbo_off = (VkDeviceSize)g_cur * MAX_VBO_VERTS * sizeof(vk_vertex);
    vkCmdBindVertexBuffers(cmd, 0, 1, &g_vbo_buf, &vbo_off);

    int query_active = 0, query_used = 0;

    uint64_t last_pipe_key = UINT64_MAX;
    int last_tex = -1;
    int last_sc[4] = { -1, -1, -1, -1 };

    for (int i = 0; i < g_num_cmds; i++) {
        const vk_draw_cmd *dc = &g_cmds[i];
        if (qpool) {
            if (dc->count_pixels && !query_active && !query_used) {
                vkCmdBeginQuery(cmd, qpool, 0, g_precise_query ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
                query_active = 1;
                query_used = 1;
            } else if (!dc->count_pixels && query_active) {
                vkCmdEndQuery(cmd, qpool, 0);
                query_active = 0;
            }
        }
        if (dc->pipe_key != last_pipe_key) {
            VkPipeline pipe = get_pipeline(dc->pipe_key);
            if (!pipe) continue;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            last_pipe_key = dc->pipe_key;
        }
        const int want_tex = dc->tex_slot * 2 + (dc->tex_filter ? 1 : 0);
        if (want_tex != last_tex) {
            vk_tex_entry *te = &g_tex_cache[dc->tex_slot];
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    g_pipe_layout, 0, 1,
                                    dc->tex_filter ? &te->desc_set_linear : &te->desc_set, 0, NULL);
            last_tex = want_tex;
        }
        if (dc->sc_x != last_sc[0] || dc->sc_y != last_sc[1] ||
            dc->sc_w != last_sc[2] || dc->sc_h != last_sc[3]) {
            VkRect2D sc = vk_scale_rect(dc->sc_x, dc->sc_y, dc->sc_w, dc->sc_h);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            last_sc[0] = dc->sc_x; last_sc[1] = dc->sc_y;
            last_sc[2] = dc->sc_w; last_sc[3] = dc->sc_h;
        }
        vkCmdSetBlendConstants(cmd, dc->blend_const);
        vkCmdPushConstants(cmd, g_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(vk_push_constants), &dc->pc);
        vkCmdDraw(cmd, dc->vert_count, 1, dc->first_vert, 0);
    }

    if (query_active) {
        vkCmdEndQuery(cmd, qpool, 0);
    }
    vkCmdEndRenderPass(cmd);
    if (tsp) ts_write(cmd, tsp, 2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    /* 3d. Copy attachments back to staging. Only at 1x: at N > 1 the frame
     * reaches the window through vk_copy_frame() at present time. */
    if (!RESIDENT) {
    VkImageMemoryBarrier post_barriers[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = g_color_img,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = g_depth_img,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 }
        }
    };
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, post_barriers);

    vkCmdCopyImageToBuffer(cmd, g_color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           F->buf, 1, &col_copy);
    if (g_batch_has_z && g_batch_zwrite) {
        VkBufferImageCopy dep_copy = {
            .bufferOffset = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
            .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 }
        };
        vkCmdCopyImageToBuffer(cmd, g_depth_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               g_zb_staging_buf, 1, &dep_copy);
    }

    VkMemoryBarrier host_mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_mb, 0, NULL, 0, NULL);
    }

    vkEndCommandBuffer(cmd);

    /* 4. Submit. Without frames in flight, wait for it now (what the CPU reads below needs it); with them,
     * the wait comes when the slot is reused (fl_retire). */
    uint64_t seq = ++g_seq;
    vkResetFences(g_dev, 1, &g_fl_fence[g_cur]);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };
    qsubmit(&si, g_fl_fence[g_cur]);
    g_fl_qused[g_cur] = query_used;
    g_fl_ts_used[g_cur] = tsp != NULL;
    for (int i = 0; i < MAX_TEX_CACHE; i++)
        if (g_tex_cache[i].used && g_tex_cache[i].batch_used == g_batch_id) g_tex_cache[i].gpu_seq = seq;
    if (!g_inflight) fl_retire(seq);

    if (have_rect && !RESIDENT) {
        VkDeviceSize fo = ((VkDeviceSize)dy0 * FB_W + dx0) * 4u, fe = ((VkDeviceSize)(dy1 - 1) * FB_W + dx1) * 4u;
        sync_range(F->mem, F->alloc, F->coh, 1, fo, fe - fo);
        if (g_batch_has_z && g_batch_zwrite)
            sync_range(g_zb_staging_mem, g_zb_alloc, g_zb_coh, 1, fo / 2, (fe - fo) / 2);
    }
    if (psp_perf_on && have_rect && !RESIDENT) {
        uint64_t px = (uint64_t)(dx1 - dx0) * (uint64_t)(dy1 - dy0);
        psp_perf_add(PSP_PERF_VK_RB_BYTES, px * (g_fb_fmt == 3 ? 4u : 2u) +
                     (g_batch_has_z && g_batch_zwrite ? px * 2u : 0u));
    }

    /* 5. Write the touched region back to guest VRAM. Only at 1x: at N > 1
     * the frame stays in the scaled target and reaches the window through
     * vk_frame() instead of a downsampled copy in guest memory. */
    if (RESIDENT) {
        /* nothing to write back */
    } else if (g_fb_fmt == 3) {
        for (int y = dy0; y < dy1; y++) {
            uint32_t row_addr = g_fb_addr + (uint32_t)(y * (int)g_fb_stride + dx0) * 4u;
            void *dst = psp_mem_ptr(row_addr, (uint32_t)(dx1 - dx0) * 4u);
            if (dst) {
                memcpy(dst, F->ptr + y * FB_W + dx0, (size_t)(dx1 - dx0) * 4u);
                psp_mem_note_write(row_addr, (uint32_t)(dx1 - dx0) * 4u);
            } else {
                for (int x = dx0; x < dx1; x++)
                    psp_write32(row_addr + (uint32_t)(x - dx0) * 4u, F->ptr[y * FB_W + x]);
            }
        }
    } else {
        for (int y = dy0; y < dy1; y++) {
            uint32_t row_addr = g_fb_addr + (uint32_t)(y * (int)g_fb_stride + dx0) * 2u;
            for (int x = dx0; x < dx1; x++)
                psp_write16(row_addr + (uint32_t)(x - dx0) * 2u,
                            (uint16_t)color_pack(F->ptr[y * FB_W + x], g_fb_fmt));
        }
    }

    if (!RESIDENT && g_batch_has_z && g_batch_zwrite && g_batch_zaddr && g_batch_zbw > 0) {
        for (int y = dy0; y < dy1; y++) {
            uint32_t row_addr = g_batch_zaddr + (uint32_t)(y * g_batch_zbw + dx0) * 2u;
            void *dst = psp_mem_ptr(row_addr, (uint32_t)(dx1 - dx0) * 2u);
            if (dst) {
                memcpy(dst, g_zb_staging_ptr + y * FB_W + dx0, (size_t)(dx1 - dx0) * 2u);
                psp_mem_note_write(row_addr, (uint32_t)(dx1 - dx0) * 2u);
            } else {
                for (int x = dx0; x < dx1; x++)
                    psp_write16(row_addr + (uint32_t)(x - dx0) * 2u, g_zb_staging_ptr[y * FB_W + x]);
            }
        }
    }

    /* What the staging holds now (see stg_state). The GPU copy back rewrote the whole fb staging, so
     * without a rectangle or off 8888 it is unknown; the z staging only changes in a batch with z. */
    if (!RESIDENT && have_rect && g_fb_fmt == 3)
        stg_record(&F->stg, g_fb_addr, g_fb_stride, 4, dx0, dy0, dx1, dy1);
    else
        F->stg.valid = 0;
    if (g_batch_has_z) {
        if (!RESIDENT && have_rect && g_batch_zaddr && g_batch_zbw > 0)
            stg_record(&g_stg_z, g_batch_zaddr, (uint32_t)g_batch_zbw, 2, dx0, dy0, dx1, dy1);
        else
            g_stg_z.valid = 0;
    }

    g_num_cmds = 0;
    g_vbo_count = 0;
    g_num_tex_uploads = 0;
    g_tex_staging_off = 0;
    g_batch_has_z = 0;
    g_batch_zwrite = 0;
    g_batch_zaddr = 0;
    g_batch_zbw = 0;
    g_batch_id++;
    g_dirty_x0 = FB_W; g_dirty_y0 = FB_H;
    g_dirty_x1 = 0;    g_dirty_y1 = 0;

    /* The next batch fills the next slot's vertex and texture regions: make sure its last user is done. */
    g_cur = (int)((g_seq + 1) % (uint64_t)g_nfl);
    if (g_seq + 1 > (uint64_t)g_nfl) fl_retire(g_seq + 1 - (uint64_t)g_nfl);
    g_vbo_ptr = g_vbo_map + (size_t)g_cur * MAX_VBO_VERTS;
    g_tex_staging_ptr = g_tex_map + (size_t)g_cur * g_tex_cap;
}

/* ---- Backend interface methods ------------------------------------------- */

static void vk_set_target(uint32_t addr, uint32_t stride, int fmt) {
    if (g_num_cmds > 0 && (addr != g_fb_addr || stride != g_fb_stride || fmt != g_fb_fmt)) {
        vk_flush();
    }
    g_fb_addr = addr;
    g_fb_stride = stride;
    g_fb_fmt = fmt;
}

/* Bilinear for this draw. In auto mode the game's TEXFILTER bit decides, with
 * one exception: the decoded video lives in VRAM at 480x272 and is stretched
 * over the whole screen, so at N > 1 nearest turns it into visible blocks.
 * Only the video is ever a VRAM texture (G0 measured that), and at 1x the
 * filter stays exactly as the game asked. */
static int tex_bilinear(const psp_draw_state *st) {
    int want = psp_render_tex_filter < 0 ? st->tex_filter : psp_render_tex_filter;
    if (psp_render_tex_filter < 0 && g_scale > 1 &&
        (st->tex_addr & PSP_ADDR_MASK) >= PSP_VRAM_BASE)
        return 1;
    return want ? 1 : 0;
}

static void emit_tri(const psp_vertex *a, const psp_vertex *b, const psp_vertex *c, int gouraud) {
    if (a->behind || b->behind || c->behind) return;
    int area = (b->x - a->x) * (c->y - a->y) - (b->y - a->y) * (c->x - a->x);
    if (area == 0) return;

    uint32_t col_a = gouraud ? a->rgba : c->rgba;
    uint32_t col_b = gouraud ? b->rgba : c->rgba;
    uint32_t col_c = c->rgba;

    /* Positions stay in guest pixels: the viewport already maps the 480x272
     * clip space onto the scaled target, so the triangles are rasterized at
     * N times the resolution without touching the geometry. */
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ a->fx, a->fy, a->z, col_a,
                                            a->u * g_uv_scale, a->v * g_uv_scale };
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ b->fx, b->fy, b->z, col_b,
                                            b->u * g_uv_scale, b->v * g_uv_scale };
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ c->fx, c->fy, c->z, col_c,
                                            c->u * g_uv_scale, c->v * g_uv_scale };
}

static void emit_sprite(const psp_vertex *a, const psp_vertex *b) {
    int x0 = a->x < b->x ? a->x : b->x, x1 = a->x > b->x ? a->x : b->x;
    int y0 = a->y < b->y ? a->y : b->y, y1 = a->y > b->y ? a->y : b->y;
    if (x0 == x1 || y0 == y1) return;
    /* the same corners with their sub-pixel fraction (== x0.. unless the
     * lane keeps it, see psp_render_subpixel) */
    float fx0 = a->x < b->x ? a->fx : b->fx, fx1 = a->x < b->x ? b->fx : a->fx;
    float fy0 = a->y < b->y ? a->fy : b->fy, fy1 = a->y < b->y ? b->fy : a->fy;

    float u0 = a->x < b->x ? a->u : b->u;
    float u1 = a->x < b->x ? b->u : a->u;
    float v0 = a->y < b->y ? a->v : b->v;
    float v1 = a->y < b->y ? b->v : a->v;
    uint32_t col = b->rgba;
    float z = b->z;

    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ fx0, fy0, z, col,
                                            u0 * g_uv_scale, v0 * g_uv_scale };
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ fx1, fy0, z, col,
                                            u1 * g_uv_scale, v0 * g_uv_scale };
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ fx0, fy1, z, col,
                                            u0 * g_uv_scale, v1 * g_uv_scale };

    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ fx1, fy0, z, col,
                                            u1 * g_uv_scale, v0 * g_uv_scale };
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ fx1, fy1, z, col,
                                            u1 * g_uv_scale, v1 * g_uv_scale };
    g_vbo_ptr[g_vbo_count++] = (vk_vertex){ fx0, fy1, z, col,
                                            u0 * g_uv_scale, v1 * g_uv_scale };
}


/* Copy one vk_draw call into the journal being recorded (guest or GE thread, the renderer is single-threaded). */
static void xj_record(const vk_draw_cmd *c) {
    xj_t *j = &g_xj[g_xj_r];
    if (j->overflow) return;
    if (j->nv + c->vert_count > XJ_MAX_VERTS || j->nc >= XJ_MAX_CMDS) { j->overflow = 1; return; }
    vk_vertex *dst = j->v + j->nv;
    memcpy(dst, g_vbo_ptr + c->first_vert, (size_t)c->vert_count * sizeof(vk_vertex));
    xj_cmd *x = &j->c[j->nc++];
    x->first = j->nv; x->count = c->vert_count;
    x->pipe = VK_NULL_HANDLE; x->pipe_key = c->pipe_key;
    x->tex_slot = c->tex_slot; x->tex_filter = c->tex_filter;
    x->sc_x = c->sc_x; x->sc_y = c->sc_y; x->sc_w = c->sc_w; x->sc_h = c->sc_h;
    memcpy(x->blend_const, c->blend_const, sizeof x->blend_const);
    x->pc = c->pc;
    vk_tex_entry *te = &g_tex_cache[c->tex_slot];
    if (te->xj_cur != j->id) { te->xj_prev = te->xj_cur; te->xj_cur = j->id; }
    /* units: a call is one unit up to 12 vertices (a sprite is 6, a strip quad 6), else pieces of 6 */
    const uint32_t n = c->vert_count, chunk = n <= 12 ? n : 6;
    uint64_t state = c->pipe_key * 0x9E3779B97F4A7C15ull + (uint64_t)c->tex_slot * 131u + (uint64_t)c->pc.flags * 7u +
                     (uint64_t)(uint32_t)c->pc.tex_w * 31u + (uint64_t)(uint32_t)c->pc.tex_h +
                     (uint64_t)c->pc.ctest_ref * 17u + (uint64_t)c->pc.ctest_mask * 23u;
    for (uint32_t o = 0; o < n && j->nu < XJ_MAX_UNITS; o += chunk) {
        const uint32_t cnt = chunk < n - o ? chunk : n - o;
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, u0 = 1e9f, v0 = 1e9f, u1 = -1e9f, v1 = -1e9f;
        for (uint32_t i = 0; i < cnt; i++) {
            const vk_vertex *v = &dst[o + i];
            if (v->u < u0) u0 = v->u;
            if (v->u > u1) u1 = v->u;
            if (v->v < v0) v0 = v->v;
            if (v->v > v1) v1 = v->v;
            if (v->x < x0) x0 = v->x;
            if (v->x > x1) x1 = v->x;
            if (v->y < y0) y0 = v->y;
            if (v->y > y1) y1 = v->y;
        }
        hfps_unit *u = &j->u[j->nu++];
        memset(u, 0, sizeof *u);
        u->x0 = x0; u->y0 = y0; u->x1 = x1; u->y1 = y1;
        u->first = j->nv + o; u->count = cnt; u->vaddr = psp_ge_vaddr;
        u->key = hfps_key(state, cnt, x1 - x0, y1 - y0, dst[o].u, dst[o].v);
        u->skey = hfps_key(state, cnt, 0.f, 0.f, 0.f, 0.f);
        u->ekey = hfps_key(state, cnt, u1 - u0, v1 - v0, u0, v0);
        if (hfps_exact && n <= 12) u->exact = (uint8_t)hfps_mark_take(u->vaddr, x0, y0, x1, y1, &u->at);
    }
    if (j->nu >= XJ_MAX_UNITS && n > 0) j->overflow = 1;
    j->nv += n;
}

/* The host's image of a hide rule in the texture cache, under an address no guest texture has. */
static int hide_image_slot(int rule, const psp_hide_image *img) {
    const uint32_t addr = 0xF0000000u + (uint32_t)rule, bytes = (uint32_t)img->w * (uint32_t)img->h * 4u;
    int slot = -1;
    for (int i = 2; i < MAX_TEX_CACHE; i++) {
        vk_tex_entry *e = &g_tex_cache[i];
        if (!e->used || e->tex_addr != addr || e->img_w != img->w || e->img_h != img->h) continue;
        if (e->data_hash == img->gen) { e->last_used = ++g_use_tick; e->batch_used = g_batch_id; return i; }
        if (e->batch_used != g_batch_id && !xj_pinned(e)) slot = i;
    }
    if (bytes > g_tex_cap) return -1;
    if (slot < 0) slot = alloc_tex_slot(img->w, img->h, PSP_TEXFMT_RGBA, 1);
    if (slot < 0) return -1;
    uint32_t off = (g_tex_staging_off + 3u) & ~3u;
    if (off + bytes > g_tex_cap || g_num_tex_uploads >= MAX_TEX_UPLOADS) { vk_flush(); off = (g_tex_staging_off + 3u) & ~3u; }
    memcpy(g_tex_staging_ptr + off, img->px, bytes);
    g_tex_staging_off = off + bytes;
    g_tex_uploads[g_num_tex_uploads++] = (vk_tex_upload){ slot, off, img->w, img->h };
    vk_tex_entry *e = &g_tex_cache[slot];
    e->tex_addr = addr;
    e->tex_w = img->w;
    e->tex_h = img->h;
    e->tex_fmt = PSP_TPSM_8888;
    e->data_hash = img->gen;
    e->last_used = ++g_use_tick;
    e->batch_used = g_batch_id;
    e->uv_scale = 1;
    e->img_src = 0;
    e->gv = 0;
    e->dkey = 0;
    return slot;
}

static void vk_draw(int prim, const psp_vertex *v, int count, const psp_draw_state *st) {
    if (!g_vk_inited && vk_init(FB_W, FB_H) != 0) {
        psp_render_software.draw(prim, v, count, st);
        return;
    }
    if (!g_fb_addr || !g_fb_stride || count <= 0) return;

    int sx0 = st->sc_x0 < 0 ? 0 : st->sc_x0;
    int sy0 = st->sc_y0 < 0 ? 0 : st->sc_y0;
    int sx1 = st->sc_x1 >= FB_W ? FB_W - 1 : st->sc_x1;
    int sy1 = st->sc_y1 >= FB_H ? FB_H - 1 : st->sc_y1;
    if (sx0 > sx1 || sy0 > sy1) return;

    int uses_z = (st->zaddr != 0 && st->zbw > 0) &&
                 ((st->clear && st->clear_depth) || (!st->clear && st->ztest));
    if (uses_z && g_batch_has_z &&
        (st->zaddr != g_batch_zaddr || st->zbw != g_batch_zbw)) {
        vk_flush();
    }

    uint32_t max_new_verts = (uint32_t)count * 3u;
    if (g_vbo_count + max_new_verts > MAX_VBO_VERTS || g_num_cmds >= MAX_DRAW_CMDS) {
        vk_flush();
    }

    float fill_uv[4], *fuv = NULL;
    if (st->tex_enable && count >= 2 && g_glyph_n) {          /* a few texels over many pixels: a fill (glyph_fill) */
        float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
        int x0 = 1 << 30, x1 = -(1 << 30), y0 = 1 << 30, y1 = -(1 << 30);
        for (int i = 0; i < count; i++) {
            if (v[i].u < u0) u0 = v[i].u;
            if (v[i].u > u1) u1 = v[i].u;
            if (v[i].v < v0) v0 = v[i].v;
            if (v[i].v > v1) v1 = v[i].v;
            if (v[i].x < x0) x0 = v[i].x;
            if (v[i].x > x1) x1 = v[i].x;
            if (v[i].y < y0) y0 = v[i].y;
            if (v[i].y > y1) y1 = v[i].y;
        }
        if (u1 - u0 <= 6.0f && v1 - v0 <= 6.0f && (x1 - x0 >= 20 || y1 - y0 >= 20)) {
            fill_uv[0] = u0; fill_uv[1] = u1; fill_uv[2] = v0; fill_uv[3] = v1;
            fuv = fill_uv;
        }
    }
    int tex_slot = resolve_texture(st, fuv);
    psp_draw_state hst;                      /* a hidden draw replaced by the host's image */
    psp_vertex hv[2];
    if ((g_hide_n || g_draw_trace_on) && st->tex_enable && g_tex_cache[tex_slot].dkey) {
        float bx0 = 1e9f, bx1 = -1e9f, by0 = 1e9f, by1 = -1e9f;
        for (int i = 0; i < count; i++) {
            if (v[i].x < bx0) bx0 = v[i].x;
            if (v[i].x > bx1) bx1 = v[i].x;
            if (v[i].y < by0) by0 = v[i].y;
            if (v[i].y > by1) by1 = v[i].y;
        }
        const uint64_t dk = g_tex_cache[tex_slot].dkey;
        if (g_draw_trace_on && bx1 >= g_draw_trace[0] && bx0 <= g_draw_trace[2] && by1 >= g_draw_trace[1] && by0 <= g_draw_trace[3])
            psp_log("draw: key=%016llx %dx%d prim=%d n=%d xy=%.1f,%.1f..%.1f,%.1f uv0=%.1f,%.1f\n", (unsigned long long)dk, st->tex_w, st->tex_h,
                    prim, count, bx0, by0, bx1, by1, v[0].u, v[0].v);
        for (int i = 0; i < g_hide_n; i++) {
            const psp_hide_rule *h = &g_hide[i];
            if (h->key != dk || bx0 < h->x0 || bx1 > h->x1 || by0 < h->y0 || by1 > h->y1) continue;
            psp_hide_image img;
            const int box[4] = { (int)bx0, (int)by0, (int)bx1, (int)by1 };
            if (g_hide_drawn[i] || !g_hide_paint || !g_hide_paint(i, box, &img)) return;
            g_hide_drawn[i] = 1;
            tex_slot = hide_image_slot(i, &img);
            if (tex_slot < 0) return;
            hst = *st;
            hst.tex_w = img.w;
            hst.tex_h = img.h;
            hst.tex_func = 0;                /* modulate: the vertex colour still fades it */
            hst.tex_alpha = 1;
            hst.tex_double = hst.ctest_enable = 0;
            hst.tex_clamp_u = hst.tex_clamp_v = 1;
            hv[0] = v[1 < count ? 1 : 0];    /* a sprite takes its colour from the second vertex */
            hv[0].x = (int)bx0 + img.x;
            hv[0].y = (int)by0 + img.y;
            hv[0].fx = (float)hv[0].x;
            hv[0].fy = (float)hv[0].y;
            hv[0].u = hv[0].v = 0.0f;
            hv[1] = hv[0];
            hv[1].x += img.cw;
            hv[1].y += img.ch;
            hv[1].fx = (float)hv[1].x;
            hv[1].fy = (float)hv[1].y;
            hv[1].u = (float)img.w;
            hv[1].v = (float)img.h;
            st = &hst;
            v = hv;
            count = 2;
            prim = PSP_PRIM_SPRITES;
            break;
        }
    }
    g_uv_scale = g_tex_cache[tex_slot].uv_scale > 0
                     ? (float)g_tex_cache[tex_slot].uv_scale : 1.0f;

    if (uses_z) {
        /* the depth buffer goes back to guest memory only if a draw of the batch changed it */
        if (st->clear ? st->clear_depth : (st->ztest && st->zwrite)) g_batch_zwrite = 1;
        g_batch_has_z = 1;
        g_batch_zaddr = st->zaddr;
        g_batch_zbw = st->zbw;
    }

    uint32_t first_vert = g_vbo_count;
    switch (prim) {
    case PSP_PRIM_SPRITES:
        for (int i = 0; i + 1 < count; i += 2) emit_sprite(&v[i], &v[i + 1]);
        break;
    case PSP_PRIM_TRIANGLES:
        for (int i = 0; i + 2 < count; i += 3) emit_tri(&v[i], &v[i + 1], &v[i + 2], st->gouraud);
        break;
    case PSP_PRIM_TRIANGLE_STRIP:
        for (int i = 0; i + 2 < count; i++) emit_tri(&v[i], &v[i + 1], &v[i + 2], st->gouraud);
        break;
    case PSP_PRIM_TRIANGLE_FAN:
        for (int i = 1; i + 1 < count; i++) emit_tri(&v[0], &v[i], &v[i + 1], st->gouraud);
        break;
    default:
        break;
    }

    uint32_t vert_count = g_vbo_count - first_vert;
    if (vert_count == 0) return;

    /* Grow the dirty rect by the vertices actually emitted, clamped to the
     * scissor; also check if UVs stay within [0, tex_w/h] so >1x bilinear
     * sampling never wraps opposite texture edges into sub-pixel borders. */
    int in_u = st->tex_enable && !st->clear && st->tex_w > 0;
    int in_v = st->tex_enable && !st->clear && st->tex_h > 0;
    const float max_u = (float)st->tex_w * g_uv_scale;
    const float max_v = (float)st->tex_h * g_uv_scale;
    for (uint32_t i = first_vert; i < g_vbo_count; i++) {
        if (in_u && (g_vbo_ptr[i].u < 0.0f || g_vbo_ptr[i].u > max_u)) in_u = 0;
        if (in_v && (g_vbo_ptr[i].v < 0.0f || g_vbo_ptr[i].v > max_v)) in_v = 0;
        int x = (int)g_vbo_ptr[i].x, y = (int)g_vbo_ptr[i].y;
        if (x < sx0) x = sx0;
        if (x > sx1) x = sx1;
        if (y < sy0) y = sy0;
        if (y > sy1) y = sy1;
        if (x < g_dirty_x0) g_dirty_x0 = x;
        if (y < g_dirty_y0) g_dirty_y0 = y;
        if (x + 1 > g_dirty_x1) g_dirty_x1 = x + 1;
        if (y + 1 > g_dirty_y1) g_dirty_y1 = y + 1;
    }

    float blend_const[4];
    uint64_t pipe_key = make_pipe_key(st, blend_const);

    const int clamp_u = st->tex_clamp_u || (g_scale > 1 && tex_bilinear(st) && in_u);
    const int clamp_v = st->tex_clamp_v || (g_scale > 1 && tex_bilinear(st) && in_v);
    uint32_t flags = (st->clear ? 1u : 0u) |
                     (st->tex_enable ? 2u : 0u) |
                     (clamp_u ? 4u : 0u) |
                     (clamp_v ? 8u : 0u) |
                     ((uint32_t)(st->tex_func & 7) << 4) |
                     (st->tex_alpha ? 128u : 0u) |
                     (st->tex_double ? 256u : 0u) |
                     (st->atest ? 512u : 0u) |
                     ((uint32_t)(st->atest_func & 7) << 10) |
                     ((uint32_t)(st->atest_ref & 0xFF) << 16) |
                     ((uint32_t)(st->atest_mask & 0xFF) << 24) |
                     ((tex_bilinear(st) ? 8192u : 0u)) |   /* F_BILINEAR */
                     ((tex_bilinear(st) && g_scale > 1 && g_hw_linear) ? 16384u : 0u) |  /* F_HWLINEAR */
                     (g_tex_cache[tex_slot].img_levels > 1 ? 32768u : 0u);     /* F_MIPS */

    uint32_t ctest_ref = (!st->clear && st->ctest_enable)
        ? ((st->ctest_ref & 0x00FFFFFFu) | ((uint32_t)(st->ctest_func & 3) << 24) | 0x80000000u)
        : 0u;
    uint32_t ctest_mask = (!st->clear && st->ctest_enable)
        ? (st->ctest_mask & 0x00FFFFFFu)
        : 0u;

    vk_push_constants pc = {
        .tex_w = (int32_t)(st->tex_w * (int)g_uv_scale),
        .tex_h = (int32_t)(st->tex_h * (int)g_uv_scale),
        .flags = flags,
        .tex_env = st->tex_env,
        .ctest_ref = ctest_ref,
        .ctest_mask = ctest_mask
    };

    int sc_x = sx0, sc_y = sy0, sc_w = sx1 - sx0 + 1, sc_h = sy1 - sy0 + 1;
    int count_pixels = !(st->clear && !st->clear_color && !st->clear_alpha);

    if (g_xj_on && __atomic_load_n(&g_xj_wanted, __ATOMIC_RELAXED)) {
        vk_draw_cmd nc = { .first_vert = first_vert, .vert_count = vert_count, .pipe_key = pipe_key, .tex_slot = tex_slot,
                           .tex_filter = tex_bilinear(st), .sc_x = sc_x, .sc_y = sc_y, .sc_w = sc_w, .sc_h = sc_h,
                           .pc = pc, .count_pixels = count_pixels };
        memcpy(nc.blend_const, blend_const, sizeof blend_const);
        xj_record(&nc);
    }

    /* Merge with previous draw command if state is identical */
    if (g_num_cmds > 0) {
        vk_draw_cmd *prev = &g_cmds[g_num_cmds - 1];
        if (prev->first_vert + prev->vert_count == first_vert &&
            prev->pipe_key == pipe_key &&
            prev->tex_slot == tex_slot &&
            prev->tex_filter == tex_bilinear(st) &&
            prev->sc_x == sc_x && prev->sc_y == sc_y &&
            prev->sc_w == sc_w && prev->sc_h == sc_h &&
            prev->count_pixels == count_pixels &&
            memcmp(prev->blend_const, blend_const, sizeof(blend_const)) == 0 &&
            memcmp(&prev->pc, &pc, sizeof(pc)) == 0) {
            prev->vert_count += vert_count;
            return;
        }
    }

    vk_draw_cmd *dc = &g_cmds[g_num_cmds++];
    dc->first_vert = first_vert;
    dc->vert_count = vert_count;
    dc->pipe_key = pipe_key;
    dc->tex_slot = tex_slot;
    dc->tex_filter = tex_bilinear(st);
    dc->sc_x = sc_x;
    dc->sc_y = sc_y;
    dc->sc_w = sc_w;
    dc->sc_h = sc_h;
    memcpy(dc->blend_const, blend_const, sizeof(blend_const));
    dc->pc = pc;
    dc->count_pixels = count_pixels;
}

static void vk_finish(void) {
    vk_flush();
}

/* Copy the scaled target to the host-visible staging buffer, once per
 * presented frame. Only the window and captures read it. */
static void vk_copy_frame(void) {
    if (!g_vk_inited || !RESIDENT) return;
    fl_retire(g_seq);   /* the frame is read on the CPU: everything submitted has to be done (and the slot-0 buffer free) */
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkResetCommandBuffer(g_cmd, 0);
    vkBeginCommandBuffer(g_cmd, &cbbi);
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = g_color_img,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    VkBufferImageCopy c = {
        .bufferOffset = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 }
    };
    vkCmdCopyImageToBuffer(g_cmd, g_color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           g_fb_staging_buf, 1, &c);
    b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    VkMemoryBarrier hb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(g_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
    vkEndCommandBuffer(g_cmd);
    vkResetFences(g_dev, 1, &g_fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &g_cmd
    };
    qsubmit(&si, g_fence);
    vkWaitForFences(g_dev, 1, &g_fence, VK_TRUE, UINT64_MAX);
    sync_range(g_fb_staging_mem, g_fb_alloc, g_fb_coh, 1, 0, (VkDeviceSize)VW * VH * 4u);
}

static void vk_present(void) {
    memset(g_hide_drawn, 0, sizeof g_hide_drawn);
    vk_flush();
    if (g_direct_live) dp_publish_front();   /* the window shows it from the GPU; no copy to host memory */
    else vk_copy_frame();
}

/* The frame at internal resolution, for the window and for captures. At 1x
 * the frame also lives in guest VRAM, so the caller can use either. */
static int vk_frame(const uint32_t **px, int *w, int *h) {
    if (!g_vk_inited || !RESIDENT) return -1;
    if (g_direct_live) vk_copy_frame();      /* a capture or a trace asked: read the frame back now */
    *px = g_fb_staging_ptr;
    *w = VW;
    *h = VH;
    /* Reduce only while the result stays at least as large as the window picture (psp_present_out_*),
     * so the window never has to enlarge a box-reduced frame (that was the blur of round 40). */
    int a = g_aa;
    if (psp_present_out_w > 0 && psp_present_out_h > 0) {
        int tw = psp_present_out_w, th = psp_present_out_h;
        if ((int64_t)th * VW < (int64_t)tw * VH) tw = (int)((int64_t)th * VW / VH);
        while (a > 1 && VW / a < tw) a /= 2;
    }
    if (a > 1) {
        /* box filter, the same average the direct present's blits make. Two channels at a time in
         * 16-bit lanes (a sum of up to 16 samples of 255 fits), rows first so the loop vectorizes. */
        const int ow = VW / a, oh = VH / a, sh = a == 4 ? 4 : 2;
        const uint32_t M = 0x00FF00FFu, rnd = (uint32_t)(a * a / 2) * 0x00010001u;
        if (!g_aa_px) g_aa_px = (uint32_t *)malloc((size_t)(VW / 2) * (VH / 2) * 4u);
        uint32_t *rs = g_rs;
        if (!rs) rs = g_rs = (uint32_t *)malloc((size_t)VW * 2u * sizeof *rs);
        if (!g_aa_px || !rs) return -1;
        uint32_t *ra = rs, *rb = rs + VW;
        for (int y = 0; y < oh; y++) {
            memset(rs, 0, (size_t)VW * 2u * sizeof *rs);
            for (int j = 0; j < a; j++) {
                const uint32_t *row = (const uint32_t *)g_fb_staging_ptr + (size_t)(y * a + j) * VW;
                for (int x = 0; x < VW; x++) { ra[x] += row[x] & M; rb[x] += (row[x] >> 8) & M; }
            }
            for (int x = 0; x < ow; x++) {
                uint32_t sa = 0, sb = 0;
                for (int i = 0; i < a; i++) { sa += ra[x * a + i]; sb += rb[x * a + i]; }
                g_aa_px[(size_t)y * ow + x] = (((sa + rnd) >> sh) & M) | ((((sb + rnd) >> sh) & M) << 8);
            }
        }
        *px = g_aa_px; *w = ow; *h = oh;
    }
    return 0;
}

const psp_render_backend psp_render_vulkan = {
    "vulkan", vk_init, vk_shutdown, vk_set_target, vk_draw, vk_finish, vk_present,
    vk_frame
};

#endif /* PSPRECOMP_VULKAN */
