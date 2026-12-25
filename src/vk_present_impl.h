/* The Vulkan backend's direct present (round 38d). Included by render_vulkan.c, which owns the
 * statics it uses; kept in a file of its own because it is a second job: showing the frame.
 *
 * Until now the frame went GPU -> host memory -> SDL texture -> GPU, even at 1x and even though the
 * renderer is Vulkan. On a phone that read-back is the cost (reading memory the GPU wrote is about
 * 100 MB/s on an Adreno 512). Here the window is a Vulkan window and the frame stays on the GPU:
 *
 *   guest thread, at sceDisplaySetFrameBuf:  vk_flush, then a GPU copy of the colour target into
 *       a "front" image (dp_publish_front) and a seq bump (display.c) that wakes the presenter.
 *   present thread (window.c):  acquire a swapchain image, blit the front image into it (aspect
 *       kept, black bars, whole multiples when they fit), draw the host overlay on top, present.
 *
 * The queue is one, so everything that touches it (the guest thread's batches, the publish, the
 * presenter's submit and present) takes g_q_lock; order on the queue is submission order, which is
 * what keeps the single front image consistent: a blit submitted after a publish sees that frame,
 * and the next publish runs after the blit. The lock is held for the presenter's submit and its
 * present call, not for the acquire. One queue also means that a present waiting for its refresh can
 * hold back every later submit, the guest's publish included: see dp_ahead_max.
 *
 * The overlay (exit dialog, speed label) is drawn by the host into a CPU buffer, as before. Done
 * twice, over black and over white, the two results give its premultiplied colour and alpha, which
 * go to the GPU as a texture only when they changed. The one overlay that reads the frame itself
 * (the speed list's sprite patches) says so (psp_window_overlay_needs_frame): the frame is read
 * back from the front image, patched, and drawn opaque, for as long as that screen is up. It also
 * says where (psp_window_overlay_rects, round 38f): only those rectangles are read from the GPU
 * (a buffer in the layout of the whole image, filled where asked), patched, and uploaded; the layer
 * is transparent outside them. Without rectangles the whole frame is read, as before. */

#include "vk_wsi.h"
#include "vk_present_shaders.h"
#include "psprecomp/window.h"

#define DP_FRAMES  2
#define DP_MAX_IMG 8

static int  g_direct_req;        /* the window is a Vulkan window and asked for the direct present */
static int  g_direct_ok;         /* the device side is ready (instance extensions, swapchain extension, resources) */
static int  g_direct_live;       /* the present path is in use; display.c then keeps no CPU copy of the frame */
static int  g_resident;          /* the frame lives only on the GPU (internal scale above 1, or the direct present) */
#define RESIDENT (g_scale > 1 || g_resident)

static VkImage          g_front_img;
static VkDeviceMemory   g_front_mem;
static VkImageView      g_front_view;
static int              g_front_valid;        /* a frame has been published */
static uint64_t         g_front_vb;           /* the guest vblank it was published at */
static uint64_t         g_ov_last_vb;         /* the vblank whose overlay layer the last present refreshed */
static uint64_t         g_presented_vb;       /* ... and the last one the presenter showed */

static VkImage          g_ov_img;
static VkDeviceMemory   g_ov_mem;
static VkImageView      g_ov_view;
static int              g_ov_ready;           /* the overlay image holds data (layout SHADER_READ_ONLY) */
static VkBuffer         g_ov_buf;
static VkDeviceMemory   g_ov_bmem;
static uint32_t        *g_ov_bptr;
static uint32_t        *g_ov_blk, *g_ov_wht, *g_ov_prev;    /* CPU: over black, over white, last uploaded */
static int              g_ov_prev_on;
static uint64_t         g_ov_gen_try, g_ov_gen_done;     /* the overlay's generation (psp_window_overlay_gen) of the last decision / of the last presented frame */
static int              g_ov_try_on, g_ov_gen_on;        /* ... and whether that decision had a layer */
static int              g_ov_prev_rect;       /* what g_ov_prev holds is a rectangle layer ... */
static int              g_ov_prev_rn;         /* ... of these rectangles (pixels) */
static int              g_ov_prev_r[8][4];
static int              g_ov_zero_ok;         /* g_ov_wht is zero outside g_ov_wr: kept between rectangle frames */
static int              g_ov_wrn;
static int              g_ov_wr[8][4];
static int              g_ov_upl_n;           /* this frame's upload: 0 the whole layer, else these rectangles of g_ov_wr */
static uint32_t        *g_ov_out;                        /* what dp_overlay decided to show */
static int              g_ov_bbox[4];                    /* frame pixels that can be non-transparent in the layer */

static VkBuffer         g_rb_buf;             /* the presenter's read-back of the front image */
static VkDeviceMemory   g_rb_mem;
static uint32_t        *g_rb_ptr;
static int              g_rb_coh = 1;
static VkDeviceSize     g_rb_alloc;

static VkCommandPool    g_dp_pool, g_pub_pool;
static VkCommandBuffer  g_dp_cmd[DP_FRAMES], g_rbk_cmd, g_pub_cmd;
static VkFence          g_dp_fence[DP_FRAMES], g_rbk_fence, g_pub_fence;
static VkSemaphore      g_dp_acq[DP_FRAMES];
static VkQueryPool      g_pub_ts, g_dp_ts[DP_FRAMES];   /* GPU timestamps (perf log): publish 2 stamps, presenter 3 */
static int              g_pub_ts_used, g_dp_ts_used[DP_FRAMES];

static VkSampler        g_dp_samp;
static VkDescriptorSetLayout g_dp_dsl;
static VkDescriptorPool g_dp_dpool;
static VkDescriptorSet  g_dp_dset;
static VkPipelineLayout g_dp_pl;
static VkShaderModule   g_dp_vs, g_dp_fs;

static VkSurfaceKHR     g_dp_surf;
static VkSwapchainKHR   g_dp_sc;
static VkFormat         g_dp_fmt;
static VkExtent2D       g_dp_ext;
static uint32_t         g_dp_nimg;
static VkImage          g_dp_img[DP_MAX_IMG];
static VkImageView      g_dp_view[DP_MAX_IMG];
static VkFramebuffer    g_dp_fbo[DP_MAX_IMG];
static VkSemaphore      g_dp_rend[DP_MAX_IMG];
static VkRenderPass     g_dp_rp;
static VkPipeline       g_dp_pipe;
static VkFormat         g_dp_rp_fmt;
static int              g_dp_need_new;        /* present said OUT_OF_DATE */
static uint32_t         g_dp_frame;
static int              g_dp_mode;            /* VK_PRESENT_MODE_* in use */
static int              g_dp_shot_ok;         /* the swapchain was made with TRANSFER_SRC */
static int              g_pw_ok;              /* VK_KHR_present_wait is on (EMOTIONALSENSE_PRESENT_WAIT=1): every present carries an id */
static uint64_t         g_pw_sent;            /* the last present id given */
static int              g_pw_started;
static pthread_mutex_t  g_pw_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t   g_pw_cv = PTHREAD_COND_INITIALIZER;     /* g_pw_sent or g_pw_k moved */
static pthread_mutex_t  g_pw_wait_m = PTHREAD_MUTEX_INITIALIZER;
static int              g_pw_retiring;        /* 1 while dp_free_swapchain tears down g_dp_sc */
static uint64_t         g_dp_sc_gen;          /* bumped on each swapchain teardown */
static uint64_t         g_pw_k, g_pw_s;       /* the newest present the screen is known to have shown, and when (dp_us) */
static double           g_pw_period = 0.0;    /* the screen's period in us, from the gaps between shown presents (0: not yet) */
static int              g_hfps_phase_acq;     /* EMOTIONALSENSE_HFPS_PHASE=acquire: the pre-42e phase (acquire + one refresh), for comparison */
static unsigned         g_test_jitter_us;     /* EMOTIONALSENSE_HFPS_TEST_JITTER_US: random sleep before each acquire (a compositor that does not hand images back on the refresh) */

static int              g_pw_avail;           /* the device offers both extensions (set by render_vulkan.c) */
static int modes_has(const int32_t *m, uint32_t n, int v) { for (uint32_t i = 0; i < n; i++) if (m[i] == v) return 1; return 0; }

static uint64_t dp_us(void);

/* Waits for g_pw_cv, with g_pw_m held, for at most `us`. */
static void dp_pw_sleep(unsigned us) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += (long)us * 1000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(&g_pw_cv, &g_pw_m, &ts);
}

/* With high fps on a FIFO swapchain, how many presents may still be waiting for the screen when the next one is made (-1: no limit).
 * On Windows (NVIDIA) the queue stands still behind a present waiting for its refresh, the guest's publish too: with one more
 * queued the publish took 2 refreshes and the game ran at half the screen's rate (37.7 fps at 75 Hz; 59.6 with none).
 * Needs present_wait. EMOTIONALSENSE_PRESENT_AHEAD=<n> | off overrides it. */
static int dp_ahead_max(void) {
    static int n = -2;
    if (n == -2) {
#ifdef _WIN32
        n = 0;
#else
        n = -1;
#endif
        const char *e = getenv("EMOTIONALSENSE_PRESENT_AHEAD");
        if (e && *e) n = *e >= '0' && *e <= '9' ? atoi(e) : -1;
    }
    return n;
}
#define DP_AHEAD_WAIT_US 50000u     /* a hidden window shows nothing: go on */

static void dp_wait_shown(void) {
    const int n = dp_ahead_max();
    if (n < 0 || !g_pw_ok || !g_dp_fifo || !__atomic_load_n(&g_xj_wanted, __ATOMIC_RELAXED)) return;
    const uint64_t t0 = dp_us();
    pthread_mutex_lock(&g_pw_m);
    for (;;) {
        const uint64_t past = dp_us() - t0;
        if (!g_pw_s || g_pw_sent <= g_pw_k + (uint64_t)n || past >= DP_AHEAD_WAIT_US) break;      /* g_pw_s 0: a new swapchain, nothing shown yet */
        dp_pw_sleep((unsigned)(DP_AHEAD_WAIT_US - past));
    }
    pthread_mutex_unlock(&g_pw_m);
}

/* Diagnostic: EMOTIONALSENSE_PHASE_LOG=<file>. "P <id> <acquire us> <journal vblank> <phase> <journal publish us> <why raw, or -> <guest vblank shown> <marked notes' vblanks since their mark>" per present (phase -1 for a
 * raw frame), "S <id> <us>" when present_wait says the screen showed it (needs EMOTIONALSENSE_PRESENT_WAIT=1). scripts/measure_phase.py. */
static FILE *g_phl;
static uint64_t g_phl_acq, g_phl_tp, g_phl_jvb;
static float g_phl_phi = -1.f, g_phl_vb;     /* g_phl_vb: the marked notes' vblanks since their mark */
static int g_phl_grid;
/* Round 42e2: the last extrapolated image stays in g_xf_color. When a guest frame arrives whose journal has no movers (a frame between two
 * note rows, a sprite set the planner could not match: ready is 0), the present is not the raw frame, which is 1.5-2 frames behind the
 * extrapolated ones around it, but that last image again: the lane holds for a refresh or two and never steps back. */
static uint64_t g_xf_jvb, g_xf_at; static double g_xf_T; static uint32_t g_xf_scene; static int g_xf_valid, g_xf_holds; static float g_xf_phi;
static int g_xf_off = -1;      /* EMOTIONALSENSE_HFPS_HOLD=0: the 42e behaviour, for comparison */
#define XF_HOLD_VB 3      /* at most this many guest vblanks after the journal it came from */
#define XF_HOLD_MAX 4     /* and at most this many presents in a row */
static const char *g_phl_why = "";      /* why a present was raw (phase -1), set by the caller (round 42e2) */
static double g_phs_T; static uint64_t g_phs_at; static int g_phs_ok;     /* the slew-limited lane place (see the extra branch) */

/* Diagnostic: waits for each present id in turn and records the time between two screen presentations (perf-shown). */
static void *dp_pw_thread(void *arg) {
    (void)arg;
    PFN_vkWaitForPresentKHR wait = (PFN_vkWaitForPresentKHR)vkGetDeviceProcAddr(g_dev, "vkWaitForPresentKHR");
    uint64_t id = 1, last = 0, last_gen = 0;
    int stuck = 0;
    while (wait) {
        if (__atomic_load_n(&g_pw_retiring, __ATOMIC_ACQUIRE)) {
            struct timespec ts = { 0, 200000 }; nanosleep(&ts, NULL); continue;
        }
        pthread_mutex_lock(&g_pw_wait_m);
        if (!__atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE)) {
            pthread_mutex_unlock(&g_pw_wait_m);
            break;
        }
        const uint64_t gen = __atomic_load_n(&g_dp_sc_gen, __ATOMIC_ACQUIRE);
        if (gen != last_gen) {
            last_gen = gen;
            id = __atomic_load_n(&g_pw_sent, __ATOMIC_ACQUIRE) + 1;
            last = 0; stuck = 0;
        }
        const VkSwapchainKHR sc = g_dp_sc;
        if (!sc || __atomic_load_n(&g_pw_retiring, __ATOMIC_ACQUIRE) ||
            id > __atomic_load_n(&g_pw_sent, __ATOMIC_ACQUIRE)) {
            pthread_mutex_unlock(&g_pw_wait_m);
            pthread_mutex_lock(&g_pw_m);
            if (id > __atomic_load_n(&g_pw_sent, __ATOMIC_ACQUIRE)) dp_pw_sleep(10000);
            else dp_pw_sleep(200);
            pthread_mutex_unlock(&g_pw_m);
            continue;
        }
        const int r = wait(g_dev, sc, id, 20000000ull);
        pthread_mutex_unlock(&g_pw_wait_m);
        if (__atomic_load_n(&g_pw_retiring, __ATOMIC_ACQUIRE)) continue;
        if (r == VK_SUCCESS) { const uint64_t t = dp_us();
            pthread_mutex_lock(&g_pw_m);
            if (g_pw_k == id - 1 && g_pw_s) { const double gap = (double)(t - g_pw_s), nom = 1e6 / (g_xj_hz > 0 ? g_xj_hz : 60);
                if (gap > nom * 0.7 && gap < nom * 1.3) g_pw_period = g_pw_period > 0 ? g_pw_period + (gap - g_pw_period) / 32.0 : gap; }
            g_pw_k = id; g_pw_s = t;
            pthread_cond_broadcast(&g_pw_cv);
            pthread_mutex_unlock(&g_pw_m);
            if (g_phl) fprintf(g_phl, "S %llu %llu\n", (unsigned long long)id, (unsigned long long)t);
            if (last) psp_perf_shown_gap(t - last);
            last = t; id++; stuck = 0; }
        else if (r == 2 /* VK_TIMEOUT */ && ++stuck < 25) continue;
        else { id = __atomic_load_n(&g_pw_sent, __ATOMIC_ACQUIRE) + 1; last = 0; stuck = 0; }   /* a new swapchain, or a present that never came */
    }
    return NULL;
}

static uint64_t dp_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

/* EMOTIONALSENSE_VK_PRESENT: direct | copy. Default: direct on Android, copy elsewhere. */
static int dp_policy(void) {
    const char *e = getenv("EMOTIONALSENSE_VK_PRESENT");
    if (e && !strcmp(e, "direct")) return 1;
    if (e && !strcmp(e, "copy")) return 0;
    if (e && *e) psp_log("vulkan: unknown EMOTIONALSENSE_VK_PRESENT '%s', using the default\n", e);
    if (psp_render_high_fps) return 1;      /* the extra frames are drawn on the GPU: they need the direct present */
#ifdef __ANDROID__
    return 1;
#else
    return 0;
#endif
}

int psp_render_direct_wanted(void) {
    return psp_render_current() == &psp_render_vulkan && dp_policy();
}

int psp_render_direct_live(void) { return __atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE); }

/* ---- device-side resources ------------------------------------------------ */

static void dp_barrier(VkCommandBuffer cb, VkImage img, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
                       VkAccessFlags sa, VkAccessFlags da, VkImageLayout ol, VkImageLayout nl) {
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = sa, .dstAccessMask = da,
        .oldLayout = ol, .newLayout = nl,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, NULL, 0, NULL, 1, &b);
}

static int dp_make_cmd(VkCommandPool pool, VkCommandBuffer *out, int n) {
    VkCommandBufferAllocateInfo a = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = (uint32_t)n
    };
    return vkAllocateCommandBuffers(g_dev, &a, out) == VK_SUCCESS ? 0 : -1;
}

static int dp_make_fence(VkFence *f, int signaled) {
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                             .flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0 };
    return vkCreateFence(g_dev, &fi, NULL, f) == VK_SUCCESS ? 0 : -1;
}

static int dp_make_sem(VkSemaphore *s) {
    VkSemaphoreCreateInfo si = { .sType = (VkStructureType)VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    return vkCreateSemaphore(g_dev, &si, NULL, s) == VK_SUCCESS ? 0 : -1;
}

/* The pieces that do not depend on the swapchain. Needs g_scale (VW, VH). */
static int dp_init_resources(void) {
    /* EMOTIONALSENSE_VK_PRESENT_FAIL=1: pretend this failed (a test of the fallback to the copy path). */
    { const char *f = getenv("EMOTIONALSENSE_VK_PRESENT_FAIL"); if (f && *f && *f != '0') return -1; }
    const VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (create_image((uint32_t)VW, (uint32_t)VH, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_front_img, &g_front_mem, &g_front_view) != 0) return -1;
    if (create_image((uint32_t)VW, (uint32_t)VH, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_ov_img, &g_ov_mem, &g_ov_view) != 0) return -1;
    if (create_buffer("overlay", (VkDeviceSize)VW * VH * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, 0,
                      &g_ov_buf, &g_ov_bmem, (void **)&g_ov_bptr, NULL, NULL) != 0) return -1;
    if (create_buffer("frame-rb", (VkDeviceSize)VW * VH * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, 1,
                      &g_rb_buf, &g_rb_mem, (void **)&g_rb_ptr, &g_rb_coh, &g_rb_alloc) != 0) return -1;
    VkCommandPoolCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                   .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g_qfam };
    if (vkCreateCommandPool(g_dev, &cp, NULL, &g_dp_pool) != VK_SUCCESS ||
        vkCreateCommandPool(g_dev, &cp, NULL, &g_pub_pool) != VK_SUCCESS) return -1;
    if (dp_make_cmd(g_dp_pool, g_dp_cmd, DP_FRAMES) || dp_make_cmd(g_dp_pool, &g_rbk_cmd, 1) ||
        dp_make_cmd(g_pub_pool, &g_pub_cmd, 1)) return -1;
    for (int i = 0; i < DP_FRAMES; i++)
        if (dp_make_fence(&g_dp_fence[i], 1)) return -1;
    if (dp_make_fence(&g_rbk_fence, 1) || dp_make_fence(&g_pub_fence, 1)) return -1;
    g_pub_ts = ts_pool(2);
    for (int i = 0; i < DP_FRAMES; i++) g_dp_ts[i] = ts_pool(4);

    VkSamplerCreateInfo smp = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
    };
    if (vkCreateSampler(g_dev, &smp, NULL, &g_dp_samp) != VK_SUCCESS) return -1;
    VkDescriptorSetLayoutBinding b = { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT };
    VkDescriptorSetLayoutCreateInfo dl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .bindingCount = 1, .pBindings = &b };
    if (vkCreateDescriptorSetLayout(g_dev, &dl, NULL, &g_dp_dsl) != VK_SUCCESS) return -1;
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1 };
    VkDescriptorPoolCreateInfo dp = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
                                      .poolSizeCount = 1, .pPoolSizes = &ps };
    if (vkCreateDescriptorPool(g_dev, &dp, NULL, &g_dp_dpool) != VK_SUCCESS) return -1;
    VkDescriptorSetAllocateInfo da = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = g_dp_dpool, .descriptorSetCount = 1, .pSetLayouts = &g_dp_dsl };
    if (vkAllocateDescriptorSets(g_dev, &da, &g_dp_dset) != VK_SUCCESS) return -1;
    VkDescriptorImageInfo ii = { .sampler = g_dp_samp, .imageView = g_ov_view,
                                 .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkWriteDescriptorSet w = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_dp_dset, .dstBinding = 0,
                               .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                               .pImageInfo = &ii };
    vkUpdateDescriptorSets(g_dev, 1, &w, 0, NULL);
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .offset = 0, .size = 16 };
    VkPipelineLayoutCreateInfo pl = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &g_dp_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    if (vkCreatePipelineLayout(g_dev, &pl, NULL, &g_dp_pl) != VK_SUCCESS) return -1;
    VkShaderModuleCreateInfo vs = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = sizeof g_vkp_vert_spv, .pCode = g_vkp_vert_spv };
    VkShaderModuleCreateInfo fs = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = sizeof g_vkp_frag_spv, .pCode = g_vkp_frag_spv };
    if (vkCreateShaderModule(g_dev, &vs, NULL, &g_dp_vs) != VK_SUCCESS ||
        vkCreateShaderModule(g_dev, &fs, NULL, &g_dp_fs) != VK_SUCCESS) return -1;
    return 0;
}


/* ---- high fps: the images and buffers the extra frames are drawn with (round 42) ----------------------
 * base/dbase: the colour and depth the published frame started from (what the target held at the publish
 * before); dsnap: depth at the last publish. xf_*: the extra frame's own target. */
static VkImage g_base_img, g_dbase_img, g_dsnap_img, g_xf_color, g_xf_depth;
static VkDeviceMemory g_base_mem, g_dbase_mem, g_dsnap_mem, g_xf_cmem, g_xf_dmem;
static VkImageView g_xf_cview, g_xf_dview;
static VkFramebuffer g_xf_fb;
static VkBuffer g_xf_vbuf;
static VkDeviceMemory g_xf_vmem;
static vk_vertex *g_xf_vptr;
static int g_xj_log_all;            /* EMOTIONALSENSE_HFPS_LOG_ALL=1: the still units too (a diagnosis) */
static int g_xj_pubs;               /* publishes since the journal was switched on */
static int g_ov_last_on;            /* the last real present had an overlay layer: extras keep it */
static int g_dp_xt_used[DP_FRAMES];

static int xf_init(void) {
    const VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkImageView v;
    VkImage *imgs[3] = { &g_base_img, &g_dbase_img, &g_dsnap_img };
    VkDeviceMemory *mems[3] = { &g_base_mem, &g_dbase_mem, &g_dsnap_mem };
    for (int i = 0; i < 3; i++) {
        const int depth = i > 0;
        if (create_image((uint32_t)VW, (uint32_t)VH, depth ? VK_FORMAT_D16_UNORM : VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, imgs[i], mems[i], &v) != 0) return -1;
        vkDestroyImageView(g_dev, v, NULL);
    }
    if (create_image((uint32_t)VW, (uint32_t)VH, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_xf_color, &g_xf_cmem, &g_xf_cview) != 0 ||
        create_image((uint32_t)VW, (uint32_t)VH, VK_FORMAT_D16_UNORM,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT, &g_xf_depth, &g_xf_dmem, &g_xf_dview) != 0) return -1;
    VkImageView fv[2] = { g_xf_cview, g_xf_dview };
    VkFramebufferCreateInfo fbci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = g_render_pass,
                                     .attachmentCount = 2, .pAttachments = fv, .width = (uint32_t)VW, .height = (uint32_t)VH, .layers = 1 };
    if (vkCreateFramebuffer(g_dev, &fbci, NULL, &g_xf_fb) != VK_SUCCESS) return -1;
    if (create_buffer("hfps-vbo", (VkDeviceSize)DP_FRAMES * XJ_MAX_VERTS * sizeof(vk_vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      host_props, 0, &g_xf_vbuf, &g_xf_vmem, (void **)&g_xf_vptr, NULL, NULL) != 0) return -1;
    for (int i = 0; i < 2; i++) {
        g_xj[i].v = (vk_vertex *)malloc((size_t)XJ_MAX_VERTS * sizeof(vk_vertex));
        g_xj[i].pv = (vk_vertex *)malloc((size_t)XJ_MAX_VERTS * sizeof(vk_vertex));
        g_xj[i].c = (xj_cmd *)malloc((size_t)XJ_MAX_CMDS * sizeof(xj_cmd));
        g_xj[i].u = (hfps_unit *)malloc((size_t)XJ_MAX_UNITS * sizeof(hfps_unit));
        if (!g_xj[i].v || !g_xj[i].pv || !g_xj[i].c || !g_xj[i].u) return -1;
        g_xj[i].id = 0;
    }
    g_xj_r = 0;
    g_xj[0].id = ++g_xj_serial;
    g_xj_generic = psp_render_high_fps >= 2;
    const char *lg = getenv("EMOTIONALSENSE_HFPS_LOG");
    if (lg && *lg) g_xj_log = fopen(lg, "w");
    const char *la = getenv("EMOTIONALSENSE_HFPS_LOG_ALL");
    g_xj_log_all = la && *la && *la != '0';
    return 0;
}

static void dp_barrier_a(VkCommandBuffer cb, VkImage img, VkImageAspectFlags asp, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
                         VkAccessFlags sa, VkAccessFlags da, VkImageLayout ol, VkImageLayout nl) {
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = sa, .dstAccessMask = da,
        .oldLayout = ol, .newLayout = nl, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img, .subresourceRange = { asp, 0, 1, 0, 1 } };
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, NULL, 0, NULL, 1, &b);
}

/* image -> image whole copy of the target size, `dst` replaced (contents not needed), left as transfer source */
static void xf_copy(VkCommandBuffer cb, VkImage src, VkImage dst, VkImageAspectFlags asp) {
    dp_barrier_a(cb, dst, asp, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy c = { .srcSubresource = { asp, 0, 0, 1 }, .dstSubresource = { asp, 0, 0, 1 }, .extent = { (uint32_t)VW, (uint32_t)VH, 1 } };
    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    dp_barrier_a(cb, dst, asp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
}

/* The guest thread, at the publish, with g_xj_m held and the colour target already a transfer source: the
 * journal of the frame becomes the presentable one. */
/* The lane is seen a steady time behind the song (the guest's frame, the GE's work, the fraction of a tick the game drops): that delay,
 * averaged, is kept for the marked notes too, so that switching them on moves nothing against the audio offset the player has set. */
static double g_mk_delay; static int g_mk_n;
static void xj_mark_delay(const xj_t *r, const hfps_unit *u) {
    const double d = (double)((int64_t)r->t_pub_us - r->clk_us - (int64_t)u->at.t_us) + (double)((u->at.y[0] - u->y0) / u->at.vy) * 16683.0;
    if (d < 0 || d > 60000) return;            /* a frame that waited on something is no measure */
    if (g_mk_n < 256) g_mk_n++;
    g_mk_delay += (d - g_mk_delay) / g_mk_n;
}

static void xj_publish(uint64_t vb) {
    xj_t *r = &g_xj[g_xj_r], *p = &g_xj[g_xj_r ^ 1];
    const int prev_ok = g_xj_pubs > 0 && !p->overflow && p->nv > 0 && p->scene == (uint32_t)psp_scene_now();
    r->scene = (uint32_t)psp_scene_now();
    memset(&r->mo, 0, sizeof r->mo);
    psp_hfps_motion m = { 0, 0 };
    if (g_xj_motion_fn && g_xj_motion_fn(&m)) { r->mo.active = 1; r->mo.vy = m.vy; r->mo.line_y = m.line_y; }
    r->nmov = 0;
    if (!r->overflow && r->nv > 0) {
        for (int i = 0; i < r->nc; i++) r->c[i].pipe = get_pipeline(r->c[i].pipe_key);
        r->nmov = hfps_plan(r->u, r->nu, prev_ok ? p->u : NULL, prev_ok ? p->nu : 0, &r->mo, g_xj_generic);
        /* effects (round 42c): the gameplay scene only; the same sprite in two frames whose position, size or colour changed */
        if (psp_render_high_fps_effects && r->scene == 3 && prev_ok) {
            r->nfx = hfps_effects(r->u, r->nu, p->u, p->nu, (const hfps_vtx *)r->v, (const hfps_vtx *)p->v);
            for (int i = 0; i < r->nu; i++) {
                const hfps_unit *u = &r->u[i];
                if (u->eff) memcpy(r->pv + u->first, p->v + u->pfirst, (size_t)u->count * sizeof(vk_vertex));
            }
        }
    }
    if (psp_perf_on && r->nfx) { psp_perf_add(PSP_PERF_HFPS_FX_UNITS, (uint64_t)r->nfx); psp_perf_count(PSP_PERF_HFPS_FX_FRAMES); }
    const hfps_unit *mk = NULL;
    for (int i = 0; i < r->nu; i++) if (r->u[i].exact) { r->u[i].sx = r->u[i].sy = 0; r->nmov++; if (!mk && r->u[i].at.vy > 0.2f && r->u[i].at.y[0] > r->u[i].at.lo + 8.f && r->u[i].at.y[0] < r->u[i].at.hi[0]) mk = &r->u[i]; }
    int repeated_lane = !hfps_exact && r->nmov > 0 && prev_ok && p->nmov > 0 && r->mo.active && p->mo.active && vb > p->vb && vb - p->vb <= 2;
    if (repeated_lane) {
        for (int i = 0; i < r->nu; i++) {
            const hfps_unit *u = &r->u[i];
            if (u->lane && u->has_d && fabsf(u->dy) > 0.02f) { repeated_lane = 0; break; }
        }
    }
    if (repeated_lane) {
        r->t_pub_us = p->t_pub_us;
        r->vb = p->vb;
    } else {
        r->t_pub_us = dp_us();
        r->vb = vb;
    }
    r->clk_us = (int64_t)dp_us() - (int64_t)psp_clock_us();
    if (mk) xj_mark_delay(r, mk);
    if (g_xj_log && (r->nmov || r->nfx || g_xj_log_all)) {
        fprintf(g_xj_log, "F %llu %d %.4f %.2f %d\n", (unsigned long long)vb, r->nmov, (double)r->mo.vy, (double)r->mo.line_y, r->nfx);
        for (int i = 0; i < r->nu; i++) {
            const hfps_unit *u = &r->u[i];
            if (u->sx == 0 && u->sy == 0 && !u->eff && !u->exact && !g_xj_log_all) continue;
            int slot = -1;
            for (int k = 0; k < r->nc; k++) if (u->first >= r->c[k].first && u->first < r->c[k].first + r->c[k].count) { slot = r->c[k].tex_slot; break; }
            fprintf(g_xj_log, "U %llu %08x %.3f %.3f %.3f %.3f %.3f %.3f %d %d %.3f %.3f %d %d %08x\n", (unsigned long long)vb,
                    slot >= 0 ? g_tex_cache[slot].tex_addr : 0u, (double)u->x0, (double)u->y0, (double)u->x1, (double)u->y1,
                    (double)u->sx, (double)u->sy, (int)u->lane, (int)u->has_d, (double)u->dx, (double)u->dy, (int)u->eff, (int)u->grow, u->vaddr);
            if (u->exact) fprintf(g_xj_log, "M %llu %08x %.4f %.4f %.3f %.3f %.3f %.5f %llu\n", (unsigned long long)vb, u->vaddr, (double)u->at.y[0],
                                  (double)u->at.y[1], (double)u->at.hi[0], (double)u->at.hi[1], (double)u->at.lo, (double)u->at.vy, (unsigned long long)u->at.t_us);
        }
        fflush(g_xj_log);
    }
    __atomic_store_n(&g_xj_pub_id, r->id, __ATOMIC_RELEASE);
    __atomic_store_n(&g_xj_ready, (r->nmov > 0 || r->nfx > 0 || r->mo.active) && !r->overflow, __ATOMIC_RELEASE);
    g_xj_pubs++;
    g_xj_r ^= 1;
    xj_t *n = &g_xj[g_xj_r];
    n->nv = 0; n->nc = 0; n->nu = 0; n->overflow = 0; n->nmov = 0; n->nfx = 0;
    n->id = ++g_xj_serial;
}

/* ---- swapchain (the presenter's thread; everything below holds g_dp_lock) --- */

static void dp_idle(void) {
    pthread_mutex_lock(&g_q_lock);
    vkDeviceWaitIdle(g_dev);
    pthread_mutex_unlock(&g_q_lock);
}

/* Scratch images for the final filter (round 40): the box-filter halvings of the supersampled frame
 * (0, 1) and the whole-number prescale of the sharp filter (2). Made when first needed, for this
 * swapchain's size, and dropped with it. */
static VkImage        g_dp_scr[3];
static VkDeviceMemory g_dp_scr_mem[3];
static VkImageView    g_dp_scr_view[3];
static int            g_dp_scr_w[3], g_dp_scr_h[3];

static int dp_scratch(int i, int w, int h) {
    if (g_dp_scr[i] && g_dp_scr_w[i] >= w && g_dp_scr_h[i] >= h) return 0;
    if (g_dp_scr[i]) return -1;              /* sizes are fixed per swapchain: never grows */
    if (create_image((uint32_t)w, (uint32_t)h, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_dp_scr[i], &g_dp_scr_mem[i], &g_dp_scr_view[i]) != 0) {
        g_dp_scr[i] = NULL;
        return -1;
    }
    g_dp_scr_w[i] = w; g_dp_scr_h[i] = h;
    return 0;
}

static void dp_free_scratch(void) {
    for (int i = 0; i < 3; i++) {
        if (!g_dp_scr[i]) continue;
        vkDestroyImageView(g_dev, g_dp_scr_view[i], NULL);
        vkDestroyImage(g_dev, g_dp_scr[i], NULL);
        vkFreeMemory(g_dev, g_dp_scr_mem[i], NULL);
        g_dp_scr[i] = NULL;
    }
}

/* One blit of the chain: src (transfer-src layout) region -> scratch i region, left in transfer-src layout. */
static void dp_scr_blit(VkCommandBuffer cb, VkImage src, int sw, int sh, int i, int w, int h, VkFilter f) {
    dp_barrier(cb, g_dp_scr[i], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit b = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .srcOffsets = { { 0, 0, 0 }, { sw, sh, 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .dstOffsets = { { 0, 0, 0 }, { w, h, 1 } }
    };
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_dp_scr[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &b, f);
    dp_barrier(cb, g_dp_scr[i], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
}

static void dp_free_swapchain(int drop_surface) {
    __atomic_store_n(&g_pw_retiring, 1, __ATOMIC_RELEASE);
    pthread_mutex_lock(&g_pw_wait_m);
    if (g_dp_sc || g_dp_nimg) dp_idle();
    dp_free_scratch();
    for (uint32_t i = 0; i < g_dp_nimg; i++) {
        if (g_dp_fbo[i]) vkDestroyFramebuffer(g_dev, g_dp_fbo[i], NULL);
        if (g_dp_view[i]) vkDestroyImageView(g_dev, g_dp_view[i], NULL);
        if (g_dp_rend[i]) vkDestroySemaphore(g_dev, g_dp_rend[i], NULL);
        g_dp_fbo[i] = NULL; g_dp_view[i] = NULL; g_dp_rend[i] = NULL;
    }
    g_dp_nimg = 0;
    /* An acquire that was never waited on leaves its semaphore signalled: make new ones. */
    for (int i = 0; i < DP_FRAMES; i++)
        if (g_dp_acq[i]) { vkDestroySemaphore(g_dev, g_dp_acq[i], NULL); g_dp_acq[i] = NULL; }
    if (g_dp_sc) { vkDestroySwapchainKHR(g_dev, g_dp_sc, NULL); g_dp_sc = NULL; }
    if (drop_surface && g_dp_surf) { vkDestroySurfaceKHR(g_inst, g_dp_surf, NULL); g_dp_surf = NULL; }
    pthread_mutex_lock(&g_pw_m);
    g_pw_k = 0; g_pw_s = 0; g_pw_period = 0.0;
    pthread_mutex_unlock(&g_pw_m);
    __atomic_fetch_add(&g_dp_sc_gen, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&g_pw_retiring, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_pw_wait_m);
}

static const char *dp_mode_name(int m) {
    return m == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : m == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" :
           m == VK_PRESENT_MODE_FIFO_KHR ? "fifo" : "other";
}

static int dp_make_pipeline(void) {
    if (g_dp_pipe && g_dp_rp_fmt == g_dp_fmt) return 0;
    if (g_dp_pipe) { vkDestroyPipeline(g_dev, g_dp_pipe, NULL); g_dp_pipe = NULL; }
    if (g_dp_rp) { vkDestroyRenderPass(g_dev, g_dp_rp, NULL); g_dp_rp = NULL; }
    VkAttachmentDescription att = {
        .format = g_dp_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .finalLayout = (VkImageLayout)VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
    };
    VkAttachmentReference ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sp = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                .colorAttachmentCount = 1, .pColorAttachments = &ref };
    VkRenderPassCreateInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1,
                                  .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sp };
    if (vkCreateRenderPass(g_dev, &rp, NULL, &g_dp_rp) != VK_SUCCESS) return -1;

    VkPipelineShaderStageCreateInfo st[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
          .module = g_dp_vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = g_dp_fs, .pName = "main" }
    };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                  .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP };
    VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                             .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                  .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
                                                  .frontFace = VK_FRONT_FACE_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT
    };
    VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                               .attachmentCount = 1, .pAttachments = &cba };
    VkDynamicState dyns[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                            .dynamicStateCount = 2, .pDynamicStates = dyns };
    VkGraphicsPipelineCreateInfo gp = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = st,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pColorBlendState = &cb, .pDynamicState = &dy,
        .layout = g_dp_pl, .renderPass = g_dp_rp, .subpass = 0
    };
    if (vkCreateGraphicsPipelines(g_dev, VK_NULL_HANDLE, 1, &gp, NULL, &g_dp_pipe) != VK_SUCCESS) return -1;
    g_dp_rp_fmt = g_dp_fmt;
    return 0;
}

/* (Re)create the swapchain for the window as it is now. -1: not possible now (no surface yet, a
 * minimised window); the caller tries again on the next frame. */
static int dp_swapchain(void) {
    dp_free_swapchain(0);
    if (!g_dp_surf) {
        uint64_t s = 0;
        if (psp_window_vk_surface(g_inst, &s) != 0 || !s) return -1;
        g_dp_surf = (VkSurfaceKHR)(uintptr_t)s;
    }
    VkSurfaceCapabilitiesKHR caps;
    int r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g_phys, g_dp_surf, &caps);
    if (r != VK_SUCCESS) {
        if (r == VK_ERROR_SURFACE_LOST_KHR) dp_free_swapchain(1);
        return -1;
    }
    VkExtent2D ext = caps.currentExtent;
    if (ext.width == 0xFFFFFFFFu) {
        int w = 0, h = 0;
        psp_window_vk_drawable(&w, &h);
        ext.width = (uint32_t)w; ext.height = (uint32_t)h;
        if (ext.width < caps.minImageExtent.width) ext.width = caps.minImageExtent.width;
        if (ext.height < caps.minImageExtent.height) ext.height = caps.minImageExtent.height;
        if (ext.width > caps.maxImageExtent.width) ext.width = caps.maxImageExtent.width;
        if (ext.height > caps.maxImageExtent.height) ext.height = caps.maxImageExtent.height;
    }
    if (!ext.width || !ext.height) return -1;

    VkSurfaceFormatKHR fm[32];
    uint32_t nf = 32;
    r = vkGetPhysicalDeviceSurfaceFormatsKHR(g_phys, g_dp_surf, &nf, fm);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return -1;
    int pick = -1;
    /* UNORM, not sRGB: the frame is already display-referred and a blit into an sRGB image would
     * encode it a second time. */
    for (uint32_t i = 0; i < nf && pick < 0; i++)
        if (fm[i].format == VK_FORMAT_B8G8R8A8_UNORM && fm[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) pick = (int)i;
    for (uint32_t i = 0; i < nf && pick < 0; i++)
        if (fm[i].format == VK_FORMAT_R8G8B8A8_UNORM && fm[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) pick = (int)i;
    if (pick < 0) { psp_report("vulkan: direct present: no UNORM surface format\n"); return -1; }

    int32_t modes[16];
    uint32_t nm = 16;
    int mode = VK_PRESENT_MODE_FIFO_KHR;
    if (vkGetPhysicalDeviceSurfacePresentModesKHR(g_phys, g_dp_surf, &nm, modes) == VK_SUCCESS) {
        const char *vs = getenv("EMOTIONALSENSE_VSYNC");
        if (vs && vs[0] == '0') {
            for (uint32_t i = 0; i < nm; i++) if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR) mode = VK_PRESENT_MODE_MAILBOX_KHR;
            if (mode == VK_PRESENT_MODE_FIFO_KHR)
                for (uint32_t i = 0; i < nm; i++) if (modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        }
    }
    g_dp_fifo = mode == VK_PRESENT_MODE_FIFO_KHR;
    const VkFlags need_use = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((caps.supportedUsageFlags & need_use) != need_use) {
        psp_report("vulkan: direct present: swapchain images cannot be a blit target and an attachment\n");
        return -1;
    }
    VkFlags usage = need_use;
    const char *shot = getenv("EMOTIONALSENSE_VK_PRESENT_SHOT");
    g_dp_shot_ok = 0;
    if (shot && *shot && (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        g_dp_shot_ok = 1;
    }
    /* High fps presents at the screen rate: the fewer images, the fewer frames queued ahead of the screen (latency) */
    uint32_t want = g_xj_on ? (caps.minImageCount < 2 ? 2 : caps.minImageCount) : caps.minImageCount + 1;
    if (caps.maxImageCount && want > caps.maxImageCount) want = caps.maxImageCount;
    if (want > DP_MAX_IMG) want = DP_MAX_IMG;
    VkSwapchainCreateInfoKHR sc = {
        .sType = (VkStructureType)VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = g_dp_surf, .minImageCount = want,
        .imageFormat = fm[pick].format, .imageColorSpace = fm[pick].colorSpace,
        .imageExtent = ext, .imageArrayLayers = 1, .imageUsage = usage,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        /* Identity: where the display is rotated against the app the compositor turns the image
         * (one more pass on the GPU, not a copy through the CPU); pre-rotating is a later saving. */
        .preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                            ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform,
        .compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                              ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        .presentMode = mode, .clipped = VK_TRUE
    };
    r = vkCreateSwapchainKHR(g_dev, &sc, NULL, &g_dp_sc);
    if (r != VK_SUCCESS) {
        g_dp_sc = NULL;
        psp_report("vulkan: direct present: vkCreateSwapchainKHR -> %s (%d)\n", vk_res_name(r), r);
        if (r == VK_ERROR_SURFACE_LOST_KHR) dp_free_swapchain(1);
        return -1;
    }
    {
        const char *vs = getenv("EMOTIONALSENSE_VSYNC");
        psp_report("vulkan: direct present: present mode %s asked, %s got (supported:%s%s%s%s), %u images asked, extent %ux%u, present_wait/present_id %s\n",
                   vs && vs[0] == '0' ? "MAILBOX/IMMEDIATE" : "FIFO", mode == VK_PRESENT_MODE_FIFO_KHR ? "FIFO" : mode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "IMMEDIATE",
                   modes_has(modes, nm, VK_PRESENT_MODE_FIFO_KHR) ? " FIFO" : "", modes_has(modes, nm, VK_PRESENT_MODE_MAILBOX_KHR) ? " MAILBOX" : "",
                   modes_has(modes, nm, VK_PRESENT_MODE_IMMEDIATE_KHR) ? " IMMEDIATE" : "", modes_has(modes, nm, 3) ? " FIFO_RELAXED" : "",
                   want, ext.width, ext.height, g_pw_ok ? "on" : g_pw_avail ? "available (EMOTIONALSENSE_PRESENT_WAIT=1 turns it on)" : "not offered");
    }
    { const char *e = getenv("EMOTIONALSENSE_HFPS_PHASE"); g_hfps_phase_acq = e && !strcmp(e, "acquire"); }
    { const char *e = getenv("EMOTIONALSENSE_HFPS_TEST_JITTER_US"); g_test_jitter_us = e ? (unsigned)atoi(e) : 0; }
    if (!g_phl && getenv("EMOTIONALSENSE_PHASE_LOG")) { g_phl = fopen(getenv("EMOTIONALSENSE_PHASE_LOG"), "w"); if (g_phl) setvbuf(g_phl, NULL, _IOLBF, 0); }
    g_dp_fmt = fm[pick].format;
    g_dp_ext = ext;
    g_dp_mode = mode;
    g_dp_nimg = DP_MAX_IMG;
    if (vkGetSwapchainImagesKHR(g_dev, g_dp_sc, &g_dp_nimg, g_dp_img) != VK_SUCCESS && g_dp_nimg == 0) {
        dp_free_swapchain(0);
        return -1;
    }
    if (g_pw_ok && !g_pw_started) {
        pthread_t th;
        if (pthread_create(&th, NULL, dp_pw_thread, NULL) == 0) { pthread_detach(th); g_pw_started = 1; psp_report("vulkan: present_wait on: perf-shown lines give the screen's own intervals\n"); }
    }
    if (dp_make_pipeline() != 0) { dp_free_swapchain(0); return -1; }
    for (uint32_t i = 0; i < g_dp_nimg; i++) {
        VkImageViewCreateInfo iv = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g_dp_img[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = g_dp_fmt,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
        };
        VkFramebufferCreateInfo fb = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = g_dp_rp,
                                       .attachmentCount = 1, .width = ext.width, .height = ext.height, .layers = 1 };
        if (vkCreateImageView(g_dev, &iv, NULL, &g_dp_view[i]) != VK_SUCCESS) { dp_free_swapchain(0); return -1; }
        fb.pAttachments = &g_dp_view[i];
        if (vkCreateFramebuffer(g_dev, &fb, NULL, &g_dp_fbo[i]) != VK_SUCCESS || dp_make_sem(&g_dp_rend[i])) {
            dp_free_swapchain(0);
            return -1;
        }
    }
    for (int i = 0; i < DP_FRAMES; i++)
        if (dp_make_sem(&g_dp_acq[i])) { dp_free_swapchain(0); return -1; }
    g_dp_need_new = 0;
    psp_perf_note("present: direct, swapchain %ux%u %s, %u images, %s%s\n", ext.width, ext.height,
                  g_dp_fmt == VK_FORMAT_B8G8R8A8_UNORM ? "B8G8R8A8" : "R8G8B8A8", g_dp_nimg, dp_mode_name(mode),
                  sc.preTransform != caps.currentTransform ? " (compositor rotates)" : "");
    psp_report("vulkan: direct present: swapchain %ux%u, %u images, %s, presents ahead %d\n", ext.width, ext.height, g_dp_nimg,
               dp_mode_name(mode), g_pw_ok ? dp_ahead_max() : -1);
    return 0;
}

/* ---- guest side: publish the frame ---------------------------------------- */

/* A GPU copy of the colour target into the front image, queued behind everything already drawn. */
static void dp_publish_front(void) {
    /* The previous copy is queued behind every batch of the frame before: this wait is the GPU finishing that
     * frame. It is not in gpu_wait_ms/s (that is the submit slots), hence its own counter. */
    uint64_t w0 = psp_perf_on ? dp_us() : 0;
    vkWaitForFences(g_dev, 1, &g_pub_fence, VK_TRUE, UINT64_MAX);
    if (psp_perf_on) psp_perf_add(PSP_PERF_PUB_WAIT_US, dp_us() - w0);
    if (g_pub_ts && g_pub_ts_used) {
        uint64_t t[2];
        if (vkGetQueryPoolResults(g_dev, g_pub_ts, 0, 2, sizeof t, t, sizeof t[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            psp_perf_gpu(PSP_GPU_PUBLISH, ts_ns(t[0], t[1]));
        g_pub_ts_used = 0;
    }
    vkResetFences(g_dev, 1, &g_pub_fence);
    const int xa = g_xj_on && __atomic_load_n(&g_xj_wanted, __ATOMIC_RELAXED);   /* the journal is kept for this frame */
    if (xa) pthread_mutex_lock(&g_xj_m);           /* the presenter's extra frame uses the images this changes */
    else if (g_xj_on) { g_xj_pubs = 0; __atomic_store_n(&g_xj_ready, 0, __ATOMIC_RELEASE); }
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkResetCommandBuffer(g_pub_cmd, 0);
    vkBeginCommandBuffer(g_pub_cmd, &bi);
    const int pts = g_pub_ts && ts_on();
    if (pts) {
        vkCmdResetQueryPool(g_pub_cmd, g_pub_ts, 0, 2);
        ts_write(g_pub_cmd, g_pub_ts, 0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    dp_barrier(g_pub_cmd, g_color_img, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    if (xa && g_xj_pubs > 0) {          /* the frame this one started from: what the front image holds, and the depth then */
        xf_copy(g_pub_cmd, g_front_img, g_base_img, VK_IMAGE_ASPECT_COLOR_BIT);
        xf_copy(g_pub_cmd, g_dsnap_img, g_dbase_img, VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    /* Whatever the front image held is replaced whole; the blit that may still be reading it was
     * submitted earlier on this queue, hence the transfer-stage dependency. */
    dp_barrier(g_pub_cmd, g_front_img, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy c = { .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                      .extent = { (uint32_t)VW, (uint32_t)VH, 1 } };
    vkCmdCopyImage(g_pub_cmd, g_color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   g_front_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    dp_barrier(g_pub_cmd, g_front_img, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    dp_barrier(g_pub_cmd, g_color_img, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (xa) {                           /* the depth at this publish, for the next frame's base */
        dp_barrier_a(g_pub_cmd, g_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        xf_copy(g_pub_cmd, g_depth_img, g_dsnap_img, VK_IMAGE_ASPECT_DEPTH_BIT);
        dp_barrier_a(g_pub_cmd, g_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    }
    if (pts) { ts_write(g_pub_cmd, g_pub_ts, 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); g_pub_ts_used = 1; }
    vkEndCommandBuffer(g_pub_cmd);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_pub_cmd };
    qsubmit(&si, g_pub_fence);
    g_front_valid = 1;
    g_front_vb = psp_display_vblanks();
    if (xa) { xj_publish(g_front_vb); pthread_mutex_unlock(&g_xj_m); }
}

/* ---- the presenter -------------------------------------------------------- */

/* Read the front image into g_rb_ptr (the presenter's own buffer and fence): the whole frame, or, with
 * `rn` > 0, only those rectangles (pixels, exclusive ends) at their places in a buffer laid out like the
 * whole image; the rest of the buffer is not touched. */
static int dp_read_rects(const int (*r)[4], int rn) {
    if (!g_front_valid) return -1;
    vkWaitForFences(g_dev, 1, &g_rbk_fence, VK_TRUE, UINT64_MAX);
    vkResetFences(g_dev, 1, &g_rbk_fence);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkResetCommandBuffer(g_rbk_cmd, 0);
    vkBeginCommandBuffer(g_rbk_cmd, &bi);
    VkBufferImageCopy c[8];
    int nc = 1;
    c[0] = (VkBufferImageCopy){ .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 } };
    if (rn > 0) {
        nc = rn > 8 ? 8 : rn;
        for (int i = 0; i < nc; i++)
            c[i] = (VkBufferImageCopy){ .bufferOffset = ((VkDeviceSize)r[i][1] * (VkDeviceSize)VW + (VkDeviceSize)r[i][0]) * 4u,
                                        .bufferRowLength = (uint32_t)VW, .bufferImageHeight = (uint32_t)VH,
                                        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                        .imageOffset = { r[i][0], r[i][1], 0 },
                                        .imageExtent = { (uint32_t)(r[i][2] - r[i][0]), (uint32_t)(r[i][3] - r[i][1]), 1 } };
    }
    vkCmdCopyImageToBuffer(g_rbk_cmd, g_front_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_rb_buf, (uint32_t)nc, c);
    VkMemoryBarrier hb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(g_rbk_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
    vkEndCommandBuffer(g_rbk_cmd);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_rbk_cmd };
    qsubmit(&si, g_rbk_fence);
    vkWaitForFences(g_dev, 1, &g_rbk_fence, VK_TRUE, UINT64_MAX);
    if (rn > 0) {
        for (int i = 0; i < nc; i++) {
            const VkDeviceSize a = c[i].bufferOffset, e = ((VkDeviceSize)(r[i][3] - 1) * (VkDeviceSize)VW + (VkDeviceSize)r[i][2]) * 4u;
            sync_range(g_rb_mem, g_rb_alloc, g_rb_coh, 1, a, e - a);
        }
    } else {
        sync_range(g_rb_mem, g_rb_alloc, g_rb_coh, 1, 0, (VkDeviceSize)VW * VH * 4u);
    }
    return 0;
}

static int dp_read_front(void) { return dp_read_rects(NULL, 0); }

/* The rectangles the overlay asked for, in pixels of the frame at this scale (clipped, empty ones dropped).
 * 0: none asked, the whole frame. */
static int dp_overlay_rects(int (*out)[4]) {
    int r[8][4];
    int n = psp_window_overlay_rects(r, 8), m = 0;
    if (n > 8) n = 8;
    for (int i = 0; i < n; i++) {
        int x0 = (int)floorf((float)r[i][0] * g_fx), y0 = (int)floorf((float)r[i][1] * g_fy);
        int x1 = (int)ceilf((float)r[i][2] * g_fx), y1 = (int)ceilf((float)r[i][3] * g_fy);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > VW) x1 = VW;
        if (y1 > VH) y1 = VH;
        if (x0 >= x1 || y0 >= y1) continue;
        out[m][0] = x0; out[m][1] = y0; out[m][2] = x1; out[m][3] = y1;
        m++;
    }
    return m;
}

static int dp_overlay_decide(int *fresh);
/* Decide the overlay layer for this presentation. Returns 1 when there is one; *fresh is set when
 * its pixels differ from what the overlay texture holds (g_ov_blk/g_ov_wht -> g_ov_prev). */
static int dp_overlay(int *fresh) {
    *fresh = 0;
    /* Same generation as at the last presented frame and nothing to read from the frame: the layer on the GPU is right. */
    const uint64_t gen = psp_window_overlay_gen();
    if (gen && gen == g_ov_gen_done && !psp_window_overlay_needs_frame()) {
        g_ov_gen_try = gen; g_ov_try_on = g_ov_gen_on;
        if (psp_perf_on) psp_perf_count(PSP_PERF_OVERLAY_REUSE);
        return g_ov_gen_on;
    }
    g_ov_gen_try = gen;
    g_ov_try_on = dp_overlay_decide(fresh);
    return g_ov_try_on;
}

/* What the overlay drew over black and over white, one pixel, as premultiplied RGBA (see dp_overlay_decide). */
static inline uint32_t dp_ov_unmix(uint32_t b, uint32_t w) {
    const uint32_t dr = ((w & 255u) - (b & 255u)) & 255u, dg = (((w >> 8) & 255u) - ((b >> 8) & 255u)) & 255u,
                   db = (((w >> 16) & 255u) - ((b >> 16) & 255u)) & 255u;
    const uint32_t a = 255u - (dr + dg + db) / 3u;
    return (b & 0x00FFFFFFu) | (a << 24);
}

static int dp_overlay_decide(int *fresh) {
    *fresh = 0;
    const size_t n = (size_t)VW * (size_t)VH;
    if (!g_ov_blk) {
        g_ov_blk = (uint32_t *)calloc(n, 4);
        g_ov_wht = (uint32_t *)malloc(n * 4);
        g_ov_prev = (uint32_t *)malloc(n * 4);
        if (!g_ov_blk || !g_ov_wht || !g_ov_prev) return 0;
    }
    uint32_t *out;
    int rr[8][4], rn = 0;
    g_ov_upl_n = 0;
    if ((rn = dp_overlay_rects(rr)) > 0) {
        /* The overlay reads or draws in a few places only: work on those, in a layer that is zero elsewhere. One that reads
         * the frame gets it there and what it makes is kept (opaque); one that only draws is unmixed there, as below. The
         * whole frame is milliseconds of CPU a present, which a label on the screen during a song cannot afford. */
        const int reads = psp_window_overlay_needs_frame();
        if (!g_ov_zero_ok || g_ov_wrn != rn || memcmp(g_ov_wr, rr, sizeof(int) * 4u * (size_t)rn) != 0) {
            memset(g_ov_wht, 0, n * 4);
            g_ov_wrn = rn;
            memcpy(g_ov_wr, rr, sizeof(int) * 4u * (size_t)rn);
            g_ov_zero_ok = 1;
        }
        if (reads) {
            if (dp_read_rects(rr, rn) != 0) return 0;
        } else if (!psp_window_overlay_apply(g_ov_blk, VW, VH)) return 0;
        for (int i = 0; i < rn; i++)
            for (int y = rr[i][1]; y < rr[i][3]; y++) {
                const size_t at = (size_t)y * VW + rr[i][0], len = (size_t)(rr[i][2] - rr[i][0]) * 4u;
                if (reads) memcpy(g_ov_wht + at, g_rb_ptr + at, len);
                else memset(g_ov_wht + at, 0xFF, len);
            }
        if (!psp_window_overlay_apply(g_ov_wht, VW, VH) && reads) return 0;
        for (int i = 0; i < rn; i++)
            for (int y = rr[i][1]; y < rr[i][3]; y++)
                for (int x = rr[i][0]; x < rr[i][2]; x++) {
                    const size_t at = (size_t)y * VW + x;
                    g_ov_wht[at] = reads ? g_ov_wht[at] | 0xFF000000u : dp_ov_unmix(g_ov_blk[at], g_ov_wht[at]);
                }
        if (!reads)     /* g_ov_blk is zero between uses; rectangles may overlap, so only after all are unmixed */
            for (int i = 0; i < rn; i++)
                for (int y = rr[i][1]; y < rr[i][3]; y++) memset(g_ov_blk + (size_t)y * VW + rr[i][0], 0, (size_t)(rr[i][2] - rr[i][0]) * 4u);
        g_ov_out = g_ov_wht;
        if (reads) psp_perf_count(PSP_PERF_OVERLAY_RB);
        /* The composite pass is scissored to this box: without it the box of an older layer cuts the patches off. */
        memcpy(g_ov_bbox, rr[0], sizeof g_ov_bbox);
        for (int i = 1; i < rn; i++) {
            if (rr[i][0] < g_ov_bbox[0]) g_ov_bbox[0] = rr[i][0];
            if (rr[i][1] < g_ov_bbox[1]) g_ov_bbox[1] = rr[i][1];
            if (rr[i][2] > g_ov_bbox[2]) g_ov_bbox[2] = rr[i][2];
            if (rr[i][3] > g_ov_bbox[3]) g_ov_bbox[3] = rr[i][3];
        }
        /* What changed, and so what goes up: the same rectangles as the layer last uploaded, and only
         * where a row differs; any other case replaces the whole layer (zero outside the rectangles). */
        const int same = g_ov_prev_on && g_ov_prev_rect && g_ov_prev_rn == rn &&
                         memcmp(g_ov_prev_r, rr, sizeof(int) * 4u * (size_t)rn) == 0;
        if (!same) { *fresh = 1; return 1; }
        for (int i = 0; i < rn && !*fresh; i++)
            for (int y = rr[i][1]; y < rr[i][3]; y++)
                if (memcmp(g_ov_prev + (size_t)y * VW + rr[i][0], g_ov_wht + (size_t)y * VW + rr[i][0],
                           (size_t)(rr[i][2] - rr[i][0]) * 4u) != 0) { *fresh = 1; break; }
        g_ov_upl_n = rn;
        return 1;
    }
    g_ov_zero_ok = 0;
    if (psp_window_overlay_needs_frame()) {
        /* The overlay reads the frame (sprite patches): give it the frame, keep what it makes whole. */
        if (dp_read_front() != 0) return 0;
        memcpy(g_ov_wht, g_rb_ptr, n * 4);
        if (!psp_window_overlay_apply(g_ov_wht, VW, VH)) return 0;
        for (size_t i = 0; i < n; i++) g_ov_wht[i] |= 0xFF000000u;
        out = g_ov_wht;
        psp_perf_count(PSP_PERF_OVERLAY_RB);
    } else {
        /* Over black the overlay leaves colour * coverage; over white that plus (1 - coverage) of
         * white. The difference is the coverage, so the pair is the layer in premultiplied RGBA.
         * An overlay that draws nothing returns 0 and leaves the buffer as it was (all zero). */
        if (!psp_window_overlay_apply(g_ov_blk, VW, VH)) return 0;
        memset(g_ov_wht, 0xFF, n * 4);
        psp_window_overlay_apply(g_ov_wht, VW, VH);
        for (size_t i = 0; i < n; i++) g_ov_wht[i] = dp_ov_unmix(g_ov_blk[i], g_ov_wht[i]);
        memset(g_ov_blk, 0, n * 4);
        out = g_ov_wht;
    }
    g_ov_out = out;
    {   /* Only this part of the layer can draw: scissoring the full-screen pass to it saves filling the rest. */
        int x0 = VW, y0 = VH, x1 = 0, y1 = 0;
        for (int y = 0; y < VH; y++) {
            const uint32_t *row = out + (size_t)y * (size_t)VW;
            for (int x = 0; x < VW; x++) if (row[x] >> 24) {
                if (x < x0) x0 = x;
                if (x + 1 > x1) x1 = x + 1;
                if (y < y0) y0 = y;
                if (y + 1 > y1) y1 = y + 1;
            }
        }
        if (x1 <= x0 || y1 <= y0 || getenv("EMOTIONALSENSE_OVERLAY_FULL")) { x0 = y0 = 0; x1 = VW; y1 = VH; }   /* env: A/B / rollback */
        g_ov_bbox[0] = x0; g_ov_bbox[1] = y0; g_ov_bbox[2] = x1; g_ov_bbox[3] = y1;
    }
    if (!g_ov_prev_on || memcmp(g_ov_prev, out, n * 4) != 0) *fresh = 1;     /* g_ov_prev is updated once it is queued */
    return 1;
}

static void dp_write_shot(const uint8_t *px, uint32_t w, uint32_t h, int bgra, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    for (uint32_t i = 0; i < w * h; i++) {
        const uint8_t *p = px + (size_t)i * 4;
        const uint8_t rgb[3] = { bgra ? p[2] : p[0], p[1], bgra ? p[0] : p[2] };
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
}


/* The picture out of a window-sized readback: the frame's own pixels when the window is a whole multiple of it (one sample
 * per frame pixel), else the whole window. */
static void dp_write_shot_cut(const uint8_t *shot, int ew, int eh, int dx, int dy, int dw, int dh, int bgra, const char *path) {
    const int fw = VW, fh = VH;
    if (dw % fw == 0 && dh % fh == 0) {
        const int k = dw / fw;
        uint8_t *cut = (uint8_t *)malloc((size_t)fw * fh * 4u);
        if (!cut) return;
        for (int y = 0; y < fh; y++)
            for (int x = 0; x < fw; x++)
                memcpy(cut + ((size_t)y * fw + x) * 4, shot + ((size_t)(dy + y * k) * ew + dx + x * k) * 4, 4);
        dp_write_shot(cut, (uint32_t)fw, (uint32_t)fh, bgra, path);
        free(cut);
    } else {
        dp_write_shot(shot, (uint32_t)ew, (uint32_t)eh, bgra, path);
    }
}

/* The presenter's extra frame: the presentable journal's frame drawn again from the base it started from with
 * its movers `phi` vblanks on, and the marked notes where they are at `shown_at` (dp_us). Takes g_xj_m and keeps it on success (the caller releases it after the submit:
 * the publish must not change the base or the journal in between). Returns the image holding it, as a transfer
 * source, or NULL (then the lock is not held). */
static VkImage dp_record_extra(VkCommandBuffer cb, uint32_t slot, float phi, float tfx, uint64_t shown_at) {
    pthread_mutex_lock(&g_xj_m);
    xj_t *j = &g_xj[g_xj_r ^ 1];
    if (!__atomic_load_n(&g_xj_ready, __ATOMIC_ACQUIRE) || j->id != g_xj_pub_id || j->overflow || j->nv == 0 || g_xj_pubs < 2) {
        pthread_mutex_unlock(&g_xj_m);
        return NULL;
    }
    static uint64_t shown_last;     /* an estimate of the screen's time a little before the last one does not move the notes up */
    if (shown_at < shown_last && shown_last - shown_at < 50000u) shown_at = shown_last;
    shown_last = shown_at;
    vk_vertex *dst = g_xf_vptr + (size_t)slot * XJ_MAX_VERTS;
    memcpy(dst, j->v, (size_t)j->nv * sizeof(vk_vertex));
    for (int i = 0; i < j->nu; i++) {
        const hfps_unit *u = &j->u[i];
        if (u->exact) {
            float vb = (float)(((double)((int64_t)shown_at - j->clk_us - (int64_t)u->at.t_us) - g_mk_delay) / 16683.0), y[2];
            vb = vb < -1.f ? -1.f : vb > 4.f ? 4.f : vb;       /* a stalled game does not carry its notes away */
            g_phl_vb = vb; g_phl_jvb = j->vb;
            hfps_place_at(&u->at, vb, y);
            const float mid = 0.5f * (u->y0 + u->y1);
            for (uint32_t k = 0; k < u->count; k++) dst[u->first + k].y = y[dst[u->first + k].y > mid];
            continue;
        }
        if (u->sx == 0.f && u->sy == 0.f) continue;
        float sh[2];
        hfps_shift(u, &j->mo, phi, sh);
        for (uint32_t k = 0; k < u->count; k++) { dst[u->first + k].x += sh[0]; dst[u->first + k].y += hfps_vtx_dy(u, phi, dst[u->first + k].y, sh[1]); }
    }
    /* effects: between the frame before (tfx 0) and this one (tfx 1): position, size and colour */
    if (j->nfx > 0) {
        for (int i = 0; i < j->nu; i++) {
            const hfps_unit *u = &j->u[i];
            if (!u->eff) continue;
            for (uint32_t k = 0; k < u->count; k++) {
                const vk_vertex *a = &j->pv[u->first + k];
                vk_vertex *d = &dst[u->first + k];
                d->x = a->x + (d->x - a->x) * tfx;
                d->y = a->y + (d->y - a->y) * tfx;
                uint32_t col = 0;
                for (int sft = 0; sft < 32; sft += 8) {
                    const float c0 = (float)((a->rgba >> sft) & 0xFF), c1 = (float)((d->rgba >> sft) & 0xFF);
                    col |= (uint32_t)(c0 + (c1 - c0) * tfx + 0.5f) << sft;
                }
                d->rgba = col;
            }
        }
    }
    /* the frame's start: the colour and depth the target held before it */
    dp_barrier_a(cb, g_xf_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    dp_barrier_a(cb, g_xf_depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy cc = { .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .extent = { (uint32_t)VW, (uint32_t)VH, 1 } };
    vkCmdCopyImage(cb, g_base_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_xf_color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cc);
    VkImageCopy dc = { .srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 }, .dstSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
                       .extent = { (uint32_t)VW, (uint32_t)VH, 1 } };
    vkCmdCopyImage(cb, g_dbase_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_xf_depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dc);
    dp_barrier_a(cb, g_xf_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    dp_barrier_a(cb, g_xf_depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    VkRenderPassBeginInfo rpbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = g_render_pass,
                                   .framebuffer = g_xf_fb, .renderArea = { { 0, 0 }, { (uint32_t)VW, (uint32_t)VH } } };
    vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp = { 0.f, 0.f, (float)VW, (float)VH, 0.f, 1.f };
    vkCmdSetViewport(cb, 0, 1, &vp);
    VkDeviceSize voff = (VkDeviceSize)slot * XJ_MAX_VERTS * sizeof(vk_vertex);
    vkCmdBindVertexBuffers(cb, 0, 1, &g_xf_vbuf, &voff);
    VkPipeline last_pipe = VK_NULL_HANDLE;
    int last_tex = -1, last_sc[4] = { -1, -1, -1, -1 };
    for (int i = 0; i < j->nc; i++) {
        const xj_cmd *c = &j->c[i];
        if (!c->pipe) continue;
        if (c->pipe != last_pipe) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, c->pipe); last_pipe = c->pipe; }
        const int want_tex = c->tex_slot * 2 + (c->tex_filter ? 1 : 0);
        if (want_tex != last_tex) {
            const vk_tex_entry *te = &g_tex_cache[c->tex_slot];
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe_layout, 0, 1,
                                    c->tex_filter ? &te->desc_set_linear : &te->desc_set, 0, NULL);
            last_tex = want_tex;
        }
        if (c->sc_x != last_sc[0] || c->sc_y != last_sc[1] || c->sc_w != last_sc[2] || c->sc_h != last_sc[3]) {
            VkRect2D sc = vk_scale_rect(c->sc_x, c->sc_y, c->sc_w, c->sc_h);
            vkCmdSetScissor(cb, 0, 1, &sc);
            last_sc[0] = c->sc_x; last_sc[1] = c->sc_y; last_sc[2] = c->sc_w; last_sc[3] = c->sc_h;
        }
        vkCmdSetBlendConstants(cb, c->blend_const);
        vkCmdPushConstants(cb, g_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(vk_push_constants), &c->pc);
        vkCmdDraw(cb, c->count, 1, c->first, 0);
    }
    vkCmdEndRenderPass(cb);
    dp_barrier_a(cb, g_xf_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    return g_xf_color;
}

static int dp_present_locked(int refit, float phi) {
    if (!g_front_valid) return 1;
    const uint64_t fvb = g_front_vb;      /* one reading: the guest may publish while this runs */
    int extra = phi >= 0.f;
    uint64_t jvb_shown = 0;               /* an extra: the vblank of the journal it is drawn from */
    float tfx = 0.f;                      /* an extra: where the effects are between the frame before and that one, 0..1 */
    /* An extra frame needs the journal of a frame with movers, and no overlay that reads the frame back. */
    if (extra && (!g_xj_on || !__atomic_load_n(&g_xj_ready, __ATOMIC_ACQUIRE) || psp_window_overlay_needs_frame())) return 1;

    if (!g_dp_sc || refit || g_dp_need_new) {
        if (dp_swapchain() != 0) return -1;
    }
    /* a raw present while the lane was just moving: hold the last extrapolated image (see g_xf_valid) */
    int hold = 0;
    if (g_xf_off < 0) { const char *e = getenv("EMOTIONALSENSE_HFPS_HOLD"); g_xf_off = e && *e == '0'; }
    if (!g_xf_off && !extra && !refit && g_xf_valid && g_xj_on && __atomic_load_n(&g_xj_wanted, __ATOMIC_RELAXED) && !psp_window_overlay_needs_frame() &&
        !__atomic_load_n(&g_xj_ready, __ATOMIC_ACQUIRE) && fvb >= g_xf_jvb && fvb - g_xf_jvb <= XF_HOLD_VB && g_xf_holds < XF_HOLD_MAX &&
        g_xf_scene == psp_scene_now())
        hold = 1;
    const uint64_t t0 = dp_us();
    uint64_t t_present_done = 0;
    uint64_t waited = 0;
    const uint32_t f = g_dp_frame % DP_FRAMES;

    /* EMOTIONALSENSE_VK_PRESENT_SHOT=<file.ppm>:<vblank>, or <prefix>:<vblank>,<vblank>,... (then
     * <prefix>_<vblank>.ppm): the swapchain image of the frame published at that vblank (the first one
     * at or after it), cut to the picture. A test aid: the compositor is not capturable from a script. */
    static char shot_path[1024], shot_file[1100];
    static uint64_t shot_vb[16];
    static int shot_n, shot_next, shot_init;
    if (!shot_init) {
        shot_init = 1;
        const char *s = getenv("EMOTIONALSENSE_VK_PRESENT_SHOT");
        const char *c = s ? strrchr(s, ':') : NULL;
        if (c) {
            snprintf(shot_path, sizeof shot_path, "%.*s", (int)(c - s), s);
            for (const char *q = c + 1; *q && shot_n < 16;) {
                char *end;
                shot_vb[shot_n++] = strtoull(q, &end, 0);
                q = *end == ',' ? end + 1 : end;
                if (end == q && *end) break;
            }
        }
    }
    /* EMOTIONALSENSE_HFPS_SHOT_EXTRA=1: the capture is of the first extra frame at or after the vblank; =both: three images of one
     * run, the real frame E, the extra drawn from it and the next real frame, written as <prefix>_<E>_real.ppm, _extra.ppm, _next.ppm
     * (every present from the vblank on is read back until a real frame, an extra from it and the real frame after it have been seen). */
    static int shot_extra = -1;
    if (shot_extra < 0) {
        const char *e = getenv("EMOTIONALSENSE_HFPS_SHOT_EXTRA");
        shot_extra = e && !strcmp(e, "both") ? 2 : e && *e && *e != '0';
    }
    /* both: the next three presents after the vblank, each with the guest's own frame at that moment beside it (raw), written when
     * the third has been drawn. Persistent host buffers, so a capture costs a GPU copy and not a stall (a stall makes the
     * presenter skip refreshes). <prefix>_<k>_shown.ppm and _raw.ppm, k = 0, 1, 2, and the phases in the log. */
    static VkBuffer both_buf[3][2];
    static VkDeviceMemory both_mem[3][2];
    static uint8_t *both_ptr[3][2];
    static uint64_t both_vb[3], both_jvb[3], both_rawvb[3];
    static float both_phi[3], both_tfx[3];
    static int both_n;
    const int want_shot = g_dp_shot_ok && shot_next < shot_n && fvb >= shot_vb[shot_next] && shot_extra < 2 && extra == shot_extra;

    uint64_t w0 = dp_us();
    vkWaitForFences(g_dev, 1, &g_dp_fence[f], VK_TRUE, UINT64_MAX);
    uint64_t w_fence = dp_us() - w0, w_acq = 0, w_img = 0;     /* the parts of `waited`, for the perf-dp line */
    waited += w_fence;
    if (g_dp_ts[f] && g_dp_ts_used[f]) {
        uint64_t t[4];
        if (vkGetQueryPoolResults(g_dev, g_dp_ts[f], 0, 4, sizeof t, t, sizeof t[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            if (g_dp_xt_used[f]) {
                psp_perf_gpu(PSP_GPU_REPLAY, ts_ns(t[0], t[3]));
                psp_perf_gpu(PSP_GPU_BLIT, ts_ns(t[3], t[1]));
            } else {
                psp_perf_gpu(PSP_GPU_BLIT, ts_ns(t[0], t[1]));
            }
            psp_perf_gpu(PSP_GPU_OVERLAY, ts_ns(t[1], t[2]));
        }
        g_dp_ts_used[f] = 0;
    }

    int ov_fresh = 0;
    int ov_on;
    if (extra && fvb == g_ov_last_vb) ov_on = g_ov_last_on;     /* the overlay changes per guest vblank, not per refresh */
    else {
        const uint64_t o0 = psp_perf_on ? dp_us() : 0;
        ov_on = dp_overlay(&ov_fresh); g_ov_last_on = ov_on; g_ov_last_vb = fvb;
        if (psp_perf_on) { psp_perf_add(PSP_PERF_OVERLAY_US, dp_us() - o0); psp_perf_count(PSP_PERF_OVERLAY_CALLS); }
    }
    if (ov_on && ov_fresh) {
        /* The staging memory is about to change: the frame still in flight may be copying from it. */
        w0 = dp_us();
        vkWaitForFences(g_dev, DP_FRAMES, g_dp_fence, VK_TRUE, UINT64_MAX);
        w_fence += dp_us() - w0;
        waited += dp_us() - w0;
        if (g_ov_upl_n > 0) {
            for (int i = 0; i < g_ov_upl_n; i++)
                for (int y = g_ov_wr[i][1]; y < g_ov_wr[i][3]; y++)
                    memcpy(g_ov_bptr + (size_t)y * VW + g_ov_wr[i][0], g_ov_out + (size_t)y * VW + g_ov_wr[i][0],
                           (size_t)(g_ov_wr[i][2] - g_ov_wr[i][0]) * 4u);
        } else {
            memcpy(g_ov_bptr, g_ov_out, (size_t)VW * VH * 4u);
        }
    }

    uint32_t idx = 0;
    int r = VK_SUCCESS;
    if (g_test_jitter_us) {   /* nanosleep, not usleep: the Windows kit (llvm-mingw) has no usleep */
        const unsigned us = (unsigned)rand() % g_test_jitter_us;
        struct timespec ts = { (time_t)(us / 1000000u), (long)(us % 1000000u) * 1000L };
        nanosleep(&ts, NULL);
    }
    w0 = dp_us();
    dp_wait_shown();
    w_img += dp_us() - w0;
    waited += dp_us() - w0;
    for (int tries = 0; tries < 2; tries++) {
        w0 = dp_us();
        r = vkAcquireNextImageKHR(g_dev, g_dp_sc, 1000000000ull, g_dp_acq[f], VK_NULL_HANDLE, &idx);
        w_acq += dp_us() - w0;
        waited += dp_us() - w0;
        if (r == VK_ERROR_OUT_OF_DATE_KHR && tries == 0) {
            if (dp_swapchain() != 0) return -1;
            continue;
        }
        break;
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        if (r == VK_ERROR_SURFACE_LOST_KHR) dp_free_swapchain(1);
        else if (r == VK_ERROR_OUT_OF_DATE_KHR) g_dp_need_new = 1;
        return -1;
    }

    g_phl_phi = -1.f; g_phl_vb = 0.f;
    g_phl_acq = dp_us();
    if (extra) {
        /* The phase at the moment the picture reaches the screen: on a FIFO swapchain the acquire returns when the
         * screen has just taken the image before, so ours is shown one refresh later; on the others, now. It is counted from
         * the publish of the newest journal, so every present while something moves is drawn for the time it will be on the screen
         * (a frame drawn as it was published would be at least that refresh old). It can go past 1 when the next frame is late. */
        pthread_mutex_lock(&g_xj_m);
        const xj_t *jj = &g_xj[g_xj_r ^ 1];
        const uint64_t tp = jj->t_pub_us;
        jvb_shown = jj->vb;
        pthread_mutex_unlock(&g_xj_m);
        const uint64_t lag_us = g_dp_fifo && g_xj_hz > 0 ? 1000000u / (uint64_t)g_xj_hz : 0;
        uint64_t shown_at = dp_us() + lag_us;
        /* Round 42e: where the compositor shows images is not tied to when the acquire returns (gamescope hands an image back when it
         * commits the next one, not on the refresh), so "acquire + one refresh" wanders by up to a refresh. With present_wait the
         * display itself is the clock: the last present known to be shown, plus one period per present since (this one is the
         * pw_sent + 1th), moved on by whole periods if that is already past. */
        if (g_pw_ok && !g_hfps_phase_acq) {
            pthread_mutex_lock(&g_pw_m);
            const uint64_t k = g_pw_k, ks = g_pw_s;
            const double per = g_pw_period > 0 ? g_pw_period : 1e6 / (g_xj_hz > 0 ? g_xj_hz : 60);
            pthread_mutex_unlock(&g_pw_m);
            const uint64_t now = dp_us(), sent = __atomic_load_n(&g_pw_sent, __ATOMIC_ACQUIRE);
            if (ks && now - ks < 200000u && sent >= k) {
                double t = (double)ks + (double)(sent + 1 - k) * per;
                if (t < (double)now) t += per * ceil(((double)now - t) / per);
                shown_at = (uint64_t)t;
                g_phl_grid = 1;
            }
        }
        phi = tp && shown_at > tp ? (float)(shown_at - tp) / 16683.0f : 0.f;
        if (phi > 4.f) phi = 4.f;       /* three refreshes of queue plus a late frame */
        /* The lane's place, T = journal vblank + phase in vblanks, must advance by the time between two presents and never go back.
         * The ideal T goes back when a guest frame is published later than the one before it predicted (the extrapolation ran past it)
         * and jumps when the late frames come in a bunch. So each present moves T from the last one by 0.5 to 1.5 times the time
         * that passed (a slew limit): a miss is absorbed over a few presents instead of showing as a step back and a jump. A
         * jump forward of more than 3 vblanks (a stall, a scene) starts over; going back never does. */
        if (!g_hfps_phase_acq && tp && shown_at > g_phs_at) {
            const double dt = (double)(shown_at - g_phs_at) / 16683.0, ideal = (double)jvb_shown + (double)phi;
            /* 1.5 times one present's step at most (a hold or a late present is caught up over a few presents, not in one jump) */
            const double hi = g_phs_T + 1.5 * (g_xf_off ? dt : dt < 60.0 / (g_xj_hz > 0 ? g_xj_hz : 60) ? dt : 60.0 / (g_xj_hz > 0 ? g_xj_hz : 60));
            if (g_phs_ok && ideal - hi < 3.0) {       /* it never starts over backwards: the journal's vblank only grows */
                const double lo = g_phs_T + 0.5 * (dt < 2.0 ? dt : 2.0);
                g_phs_T = ideal < lo ? lo : ideal > hi ? hi : ideal;
            } else g_phs_T = ideal;
            g_phs_ok = 1;
            phi = (float)(g_phs_T - (double)jvb_shown);
            if (phi < 0.f) phi = 0.f;
            if (phi > 4.f) phi = 4.f;
        } else g_phs_ok = 0;
        g_phs_at = shown_at;
        /* The effects are drawn one frame behind the lane: between the frame before the journal and the journal, over the
         * span of phases a frame is shown for (from the refresh it takes to reach the screen on). */
        tfx = phi - (float)(lag_us ? lag_us : 1000000u / (uint64_t)(g_xj_hz > 0 ? g_xj_hz : 60)) / 16683.0f;
        tfx = tfx < 0.f ? 0.f : tfx > 1.f ? 1.f : tfx;
        g_phl_phi = phi; g_phl_tp = tp; g_phl_jvb = jvb_shown;
    } else if (hold) {
        g_phl_phi = g_xf_phi; g_phl_jvb = g_xf_jvb; g_phl_why = "hold";
    }

    /* Where the picture goes: the frame's aspect, whole multiples when the window is one. */
    const int fw = VW, fh = VH, ew = (int)g_dp_ext.width, eh = (int)g_dp_ext.height;
    int dw, dh;
    if (ew % fw == 0 && eh % fh == 0) {
        const int k = ew / fw < eh / fh ? ew / fw : eh / fh;
        dw = fw * k; dh = fh * k;
    } else {
        dw = ew; dh = (int)((int64_t)ew * fh / fw);
        if (dh > eh) { dh = eh; dw = (int)((int64_t)eh * fw / fh); }
    }
    const int dx = (ew - dw) / 2, dy = (eh - dh) / 2;

    VkCommandBuffer cb = g_dp_cmd[f];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(cb, &bi);
    const int pts = g_dp_ts[f] && ts_on();
    if (pts) {
        vkCmdResetQueryPool(cb, g_dp_ts[f], 0, 4);
        ts_write(cb, g_dp_ts[f], 0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    if (ov_on && ov_fresh) {
        /* A whole new layer replaces the old one (contents not needed); a partial one is written over it. */
        dp_barrier(cb, g_ov_img, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   g_ov_ready ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                   g_ov_upl_n > 0 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy c[8];
        uint32_t nc = 1;
        c[0] = (VkBufferImageCopy){ .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                    .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 } };
        if (g_ov_upl_n > 0) {
            nc = (uint32_t)g_ov_upl_n;
            for (uint32_t i = 0; i < nc; i++)
                c[i] = (VkBufferImageCopy){
                    .bufferOffset = ((VkDeviceSize)g_ov_wr[i][1] * (VkDeviceSize)VW + (VkDeviceSize)g_ov_wr[i][0]) * 4u,
                    .bufferRowLength = (uint32_t)VW, .bufferImageHeight = (uint32_t)VH,
                    .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                    .imageOffset = { g_ov_wr[i][0], g_ov_wr[i][1], 0 },
                    .imageExtent = { (uint32_t)(g_ov_wr[i][2] - g_ov_wr[i][0]), (uint32_t)(g_ov_wr[i][3] - g_ov_wr[i][1]), 1 } };
        }
        vkCmdCopyBufferToImage(cb, g_ov_buf, g_ov_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, nc, c);
        dp_barrier(cb, g_ov_img, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        g_ov_ready = 1;
    }
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkImage si = g_dp_img[idx];
    dp_barrier(cb, si, wait_stage, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (dw != ew || dh != eh) {
        VkClearColorValue black = { .float32 = { 0.f, 0.f, 0.f, 1.f } };
        VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cb, si, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rng);
        dp_barrier(cb, si, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }
    /* The chain: box-filter halvings for the supersampling (a 2:1 linear blit is exactly a 2x2 box),
     * then the final filter. sharp = whole-number nearest prescale, then linear to the final size;
     * it needs at least 2x to be worth it, below that it is plain linear. */
    VkImage cur = g_front_img;
    int xj_locked = 0, did_extra = 0;
    if (extra) {
        VkImage x = dp_record_extra(cb, f, phi, tfx, g_phs_at);
        if (x) {
            cur = x; xj_locked = 1; did_extra = 1;
            g_xf_valid = 1; g_xf_holds = 0; g_xf_jvb = jvb_shown; g_xf_phi = phi; g_xf_scene = psp_scene_now(); g_xf_T = g_phs_T; g_xf_at = g_phs_at;
        }
        else if (!g_xf_off && g_xf_valid && fvb >= g_xf_jvb && fvb - g_xf_jvb <= XF_HOLD_VB && g_xf_scene == psp_scene_now()) {
            /* the guest published a frame without movers between the phase and the record: hold, do not show the raw frame */
            cur = g_xf_color; g_xf_holds++; hold = 1;
            g_phs_T = g_xf_T; g_phs_at = g_xf_at;      /* the lane did not move: the next present catches up from where it was shown */
            g_phl_phi = g_xf_phi; g_phl_jvb = g_xf_jvb; g_phl_why = "hold";
        }
        else if (pts) { /* nothing recorded: the stamps below still read as zero-length */ }
    }
    else if (hold) { cur = g_xf_color; g_xf_holds++; }
    if (pts) ts_write(cb, g_dp_ts[f], 3, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    g_dp_xt_used[f] = pts && did_extra;
    int cw = fw, ch = fh;
    /* Box-filter halvings only while the half still covers the final rectangle (drawn size -> window
     * rectangle without a later enlargement); the last step to the exact size is the final linear blit. */
    for (int a = g_aa, n = 0; a > 1 && n < 2 && cw / 2 >= dw && ch / 2 >= dh; a /= 2, n++) {
        if (dp_scratch(n, fw / 2, fh / 2) != 0) break;
        dp_scr_blit(cb, cur, cw, ch, n, cw / 2, ch / 2, VK_FILTER_LINEAR);
        cur = g_dp_scr[n]; cw /= 2; ch /= 2;
    }
    VkFilter ff = psp_present_filter == 0 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    if (psp_present_filter == 1) {
        if (dw % cw == 0 && dh % ch == 0) ff = VK_FILTER_NEAREST;
        else if (dw >= 2 * cw && dh >= 2 * ch) {
            const int k = (dw + cw - 1) / cw > (dh + ch - 1) / ch ? (dw + cw - 1) / cw : (dh + ch - 1) / ch;
            if (dp_scratch(2, ew * 3 / 2 + 1, eh * 3 / 2 + 1) == 0) {
                dp_scr_blit(cb, cur, cw, ch, 2, cw * k, ch * k, VK_FILTER_NEAREST);
                cur = g_dp_scr[2]; cw *= k; ch *= k;
            }
        }
    }
    VkImageBlit blit = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .srcOffsets = { { 0, 0, 0 }, { cw, ch, 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstOffsets = { { dx, dy, 0 }, { dx + dw, dy + dh, 1 } }
    };
    vkCmdBlitImage(cb, cur, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, si, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &blit, ff);
    if (pts) ts_write(cb, g_dp_ts[f], 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    if (ov_on) {
        dp_barrier(cb, si, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderPassBeginInfo rb = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = g_dp_rp,
                                     .framebuffer = g_dp_fbo[idx], .renderArea = { { 0, 0 }, g_dp_ext } };
        vkCmdBeginRenderPass(cb, &rb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_dp_pipe);
        VkViewport vp = { 0.f, 0.f, (float)ew, (float)eh, 0.f, 1.f };
        /* Blending is premultiplied: transparent pixels add nothing, so only the layer's non-empty box needs shading. */
        int bx0 = dx + (int)floorf((float)g_ov_bbox[0] * (float)dw / (float)VW) - 2;
        int by0 = dy + (int)floorf((float)g_ov_bbox[1] * (float)dh / (float)VH) - 2;
        int bx1 = dx + (int)ceilf((float)g_ov_bbox[2] * (float)dw / (float)VW) + 2;
        int by1 = dy + (int)ceilf((float)g_ov_bbox[3] * (float)dh / (float)VH) + 2;
        if (bx0 < 0) bx0 = 0;
        if (by0 < 0) by0 = 0;
        if (bx1 > (int)g_dp_ext.width) bx1 = (int)g_dp_ext.width;
        if (by1 > (int)g_dp_ext.height) by1 = (int)g_dp_ext.height;
        if (bx1 <= bx0 || by1 <= by0) { bx0 = 0; by0 = 0; bx1 = (int)g_dp_ext.width; by1 = (int)g_dp_ext.height; }
        VkRect2D sc = { { bx0, by0 }, { (uint32_t)(bx1 - bx0), (uint32_t)(by1 - by0) } };
        vkCmdSetViewport(cb, 0, 1, &vp);
        vkCmdSetScissor(cb, 0, 1, &sc);
        const float rect[4] = { 2.f * (float)dx / (float)ew - 1.f, 2.f * (float)dy / (float)eh - 1.f,
                                2.f * (float)(dx + dw) / (float)ew - 1.f, 2.f * (float)(dy + dh) / (float)eh - 1.f };
        vkCmdPushConstants(cb, g_dp_pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof rect, rect);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_dp_pl, 0, 1, &g_dp_dset, 0, NULL);
        vkCmdDraw(cb, 4, 1, 0, 0);
        vkCmdEndRenderPass(cb);       /* the pass leaves the image in PRESENT_SRC */
    } else {
        dp_barrier(cb, si, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   (VkImageLayout)VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    }
    if (pts) { ts_write(cb, g_dp_ts[f], 2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); g_dp_ts_used[f] = 1; }
    VkBuffer shot_buf = NULL;
    VkDeviceMemory shot_mem = NULL;
    uint8_t *shot_ptr = NULL;
    int both_slot = -1;
    /* the buffers are made a second before the capture, so that the capture itself does no allocation */
    const int both_armed = g_dp_shot_ok && shot_extra == 2 && shot_next < shot_n && both_n < 3 && fvb + 90 >= shot_vb[shot_next];
    if (both_armed) {
        for (int t = 0; t < 3; t++)
            for (int k = 0; k < 2; k++) {
                const size_t nb = k ? (size_t)VW * VH * 4u : (size_t)ew * eh * 4u;
                if (!both_ptr[t][k])
                    create_buffer("present-shot", (VkDeviceSize)nb, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                                  &both_buf[t][k], &both_mem[t][k], (void **)&both_ptr[t][k], NULL, NULL);
            }
    }
    if (both_armed && fvb >= shot_vb[shot_next]) {
        both_slot = both_n;
        for (int k = 0; k < 2 && both_slot >= 0; k++) {
            if (!both_ptr[both_slot][k]) both_slot = -1;
        }
        if (both_slot >= 0) {
            both_vb[both_slot] = fvb; both_jvb[both_slot] = extra ? jvb_shown : 0; both_phi[both_slot] = extra ? phi : -1.f; both_tfx[both_slot] = tfx;
            both_n++;
            VkBufferImageCopy rc = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { (uint32_t)VW, (uint32_t)VH, 1 } };
            vkCmdCopyImageToBuffer(cb, g_front_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, both_buf[both_slot][1], 1, &rc);
        }
    }
    if (both_slot >= 0 || (want_shot && create_buffer("present-shot", (VkDeviceSize)ew * eh * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                                   &shot_buf, &shot_mem, (void **)&shot_ptr, NULL, NULL) == 0)) {
        if (both_slot >= 0) { shot_buf = both_buf[both_slot][0]; shot_ptr = both_ptr[both_slot][0]; }
        dp_barrier(cb, si, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_READ_BIT,
                   VK_ACCESS_TRANSFER_READ_BIT, (VkImageLayout)VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy c = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                .imageExtent = { (uint32_t)ew, (uint32_t)eh, 1 } };
        vkCmdCopyImageToBuffer(cb, si, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shot_buf, 1, &c);
        dp_barrier(cb, si, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                   0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, (VkImageLayout)VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        VkMemoryBarrier hb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                               .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(cb);

    vkResetFences(g_dev, 1, &g_dp_fence[f]);
    VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &g_dp_acq[f], .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1, .pCommandBuffers = &cb,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &g_dp_rend[idx]
    };
    VkPresentInfoKHR pi = { .sType = (VkStructureType)VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1,
                            .pWaitSemaphores = &g_dp_rend[idx], .swapchainCount = 1, .pSwapchains = &g_dp_sc,
                            .pImageIndices = &idx };
    uint64_t pw_id = 0;
    VkPresentIdKHR pid = { .sType = (VkStructureType)VK_STRUCTURE_TYPE_PRESENT_ID_KHR, .swapchainCount = 1, .pPresentIds = &pw_id };
    pthread_mutex_lock(&g_q_lock);
    if (g_pw_ok) { pw_id = g_pw_sent + 1; pi.pNext = &pid; }
    if (both_slot >= 0) both_rawvb[both_slot] = g_front_vb;      /* the guest frame the raw copy holds: the newest at the submit */
    vkQueueSubmit(g_queue, 1, &sub, g_dp_fence[f]);
    if (xj_locked) pthread_mutex_unlock(&g_xj_m);     /* the publish may go on: the replay is queued before its copies */
    w0 = dp_us();
    r = vkQueuePresentKHR(g_queue, &pi);
    t_present_done = dp_us();
    waited += t_present_done - w0;
    pthread_mutex_unlock(&g_q_lock);
    if (g_pw_ok && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
        pthread_mutex_lock(&g_pw_m);
        __atomic_store_n(&g_pw_sent, pw_id, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&g_pw_cv);
        pthread_mutex_unlock(&g_pw_m);
    }
    g_dp_frame++;
    if (g_phl && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR))
        fprintf(g_phl, "P %llu %llu %llu %.4f %llu %s %llu %.4f\n", (unsigned long long)(g_pw_ok ? pw_id : g_dp_frame), (unsigned long long)g_phl_acq,
                (unsigned long long)g_phl_jvb, (double)g_phl_phi, (unsigned long long)g_phl_tp, hold ? "hold" : extra && !did_extra ? "no-journal" : *g_phl_why ? g_phl_why : "-", (unsigned long long)fvb, (double)g_phl_vb);
    g_presented_vb = fvb;
    g_ov_gen_done = g_ov_gen_try; g_ov_gen_on = g_ov_try_on;     /* queued: the layer on the GPU is the one of this generation */
    if (ov_on && ov_fresh) {
        if (g_ov_upl_n > 0) {
            for (int i = 0; i < g_ov_upl_n; i++)
                for (int y = g_ov_wr[i][1]; y < g_ov_wr[i][3]; y++)
                    memcpy(g_ov_prev + (size_t)y * VW + g_ov_wr[i][0], g_ov_out + (size_t)y * VW + g_ov_wr[i][0],
                           (size_t)(g_ov_wr[i][2] - g_ov_wr[i][0]) * 4u);
        } else {
            memcpy(g_ov_prev, g_ov_out, (size_t)VW * VH * 4u);
        }
        g_ov_prev_on = 1;
        g_ov_prev_rect = g_ov_zero_ok;
        g_ov_prev_rn = g_ov_zero_ok ? g_ov_wrn : 0;
        if (g_ov_zero_ok) memcpy(g_ov_prev_r, g_ov_wr, sizeof(int) * 4u * (size_t)g_ov_wrn);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR) g_dp_need_new = 1;
    else if (r == VK_ERROR_SURFACE_LOST_KHR) dp_free_swapchain(1);

    if (shot_ptr && both_slot >= 0) {
        if (both_n == 3) {
            vkWaitForFences(g_dev, DP_FRAMES, g_dp_fence, VK_TRUE, UINT64_MAX);
            for (int t = 0; t < 3; t++) {
                snprintf(shot_file, sizeof shot_file, "%s_%d_shown.ppm", shot_path, t);
                dp_write_shot_cut(both_ptr[t][0], ew, eh, dx, dy, dw, dh, g_dp_fmt == VK_FORMAT_B8G8R8A8_UNORM, shot_file);
                snprintf(shot_file, sizeof shot_file, "%s_%d_raw.ppm", shot_path, t);
                dp_write_shot(both_ptr[t][1], (uint32_t)VW, (uint32_t)VH, 0, shot_file);
                psp_log("vulkan: direct present: shot %d: guest vblank %llu, raw vblank %llu, journal %llu, phase %.4f, effects at %.4f, shown at %dx%d (picture %dx%d at %d,%d)\n",
                        t, (unsigned long long)both_vb[t], (unsigned long long)both_rawvb[t], (unsigned long long)both_jvb[t], (double)both_phi[t], (double)both_tfx[t], ew, eh, dw, dh, dx, dy);
            }
            shot_next++;
        }
    } else if (shot_ptr && both_slot < 0) {
        vkWaitForFences(g_dev, 1, &g_dp_fence[f], VK_TRUE, UINT64_MAX);
        if (shot_n == 1 && strstr(shot_path, ".ppm")) snprintf(shot_file, sizeof shot_file, "%s", shot_path);
        else snprintf(shot_file, sizeof shot_file, "%s_%llu.ppm", shot_path, (unsigned long long)fvb);
        dp_write_shot_cut(shot_ptr, ew, eh, dx, dy, dw, dh, g_dp_fmt == VK_FORMAT_B8G8R8A8_UNORM, shot_file);
        shot_next++;
        psp_log("vulkan: direct present: captured the swapchain image of vblank %llu to %s\n",
                (unsigned long long)fvb, shot_file);
        vkDestroyBuffer(g_dev, shot_buf, NULL);
        vkFreeMemory(g_dev, shot_mem, NULL);
    }

    if (psp_perf_on) {
        if (did_extra) psp_perf_count(PSP_PERF_HFPS_EXTRAS);
        psp_perf_count(PSP_PERF_PRESENTS);
        psp_perf_present_done(t_present_done);
        psp_perf_add(PSP_PERF_PRESENT_US, dp_us() - t0);
        if (did_extra) psp_perf_add(PSP_PERF_HFPS_US, dp_us() - t0);
        psp_perf_add(PSP_PERF_PRESENT_WAIT_US, waited);
        psp_perf_add(PSP_PERF_DP_FENCE_US, w_fence);
        psp_perf_add(PSP_PERF_DP_ACQUIRE_US, w_acq);
        psp_perf_add(PSP_PERF_DP_IMAGE_US, w_img);
        psp_perf_add(PSP_PERF_DP_CALL_US, waited - w_fence - w_acq - w_img);
    }
    return 0;
}

/* Called by the presenter thread for each frame to show. 0 shown, 1 nothing to show yet, -1 not now
 * (no surface: the caller tries again shortly). */
int psp_render_direct_present(int refit) {
    if (!__atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE)) return -1;
    /* A new guest frame while the journal has something that moves is drawn like an extra (phase 0 or later, for the time it
     * will be on the screen), never as the raw frame, which is at least a refresh old when it appears. */
    const int fresh = (refit & 2) && !(refit & 1);
    refit &= 1;
    pthread_mutex_lock(&g_dp_lock);
    const int as_extra = fresh && g_xj_on && __atomic_load_n(&g_xj_ready, __ATOMIC_ACQUIRE) && !psp_window_overlay_needs_frame();
    g_phl_why = as_extra ? "" : (refit & 1) ? "refit" : !fresh ? "repeat" : !g_xj_on ? "xj-off" :
                !__atomic_load_n(&g_xj_ready, __ATOMIC_ACQUIRE) ? "not-ready" : "overlay";
    int rc = __atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE) ? dp_present_locked(refit, as_extra ? 0.f : -1.f) : -1;
    pthread_mutex_unlock(&g_dp_lock);
    return rc;
}

int psp_render_direct_present_extra(uint64_t t_pub_us) {
    if (!__atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE) || !g_xj_on) return -1;
    __atomic_store_n(&g_xj_tpub_us, t_pub_us, __ATOMIC_RELAXED);
    pthread_mutex_lock(&g_dp_lock);
    g_phl_why = "";
    int rc = __atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE) ? dp_present_locked(0, 0.f) : -1;
    pthread_mutex_unlock(&g_dp_lock);
    return rc;
}

int psp_render_hfps_ready(void) { return g_xj_on && __atomic_load_n(&g_xj_ready, __ATOMIC_ACQUIRE); }
void psp_render_hfps_rate(int hz) { __atomic_store_n(&g_xj_wanted, hz > 62, __ATOMIC_RELAXED); g_xj_hz = hz; }
int psp_render_present_paces(void) { return g_dp_fifo; }

/* The Android activity went to the background: its window is about to disappear, and the surface
 * with it. Give both up; the next presentation makes new ones. */
void psp_render_direct_suspend(void) {
    if (!__atomic_load_n(&g_direct_live, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&g_dp_lock);
    if (g_dp_sc || g_dp_surf) dp_free_swapchain(1);
    pthread_mutex_unlock(&g_dp_lock);
}

static void dp_shutdown(void) {
    if (!g_direct_ok) return;
    pthread_mutex_lock(&g_dp_lock);
    __atomic_store_n(&g_direct_live, 0, __ATOMIC_RELEASE);
    dp_free_swapchain(1);
    pthread_mutex_unlock(&g_dp_lock);
}
