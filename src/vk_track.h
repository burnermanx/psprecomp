/* Every Vulkan object the renderer makes is remembered here, so that vk_shutdown() can give all of them back (round 36: a game
 * that is unloaded from a long-lived process must leave nothing on the GPU). The create calls are wrapped, the destroy calls
 * forget; what is still known at the end is destroyed in dependency order. Include after vk_mini.h and vk_wsi.h. */
#ifndef PSPRECOMP_VK_TRACK_H
#define PSPRECOMP_VK_TRACK_H

VKAPI_ATTR void VKAPI_CALL vkDestroySampler(VkDevice, VkSampler, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(VkDevice, VkQueryPool, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(VkDevice, VkCommandPool, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance, const VkAllocationCallbacks*);

enum { VT_FB, VT_PIPE, VT_PL, VT_DSL, VT_DPOOL, VT_SHM, VT_RP, VT_SAMP, VT_VIEW, VT_IMG, VT_BUF, VT_MEM, VT_FENCE, VT_SEM, VT_QP, VT_CP, VT_N };

static struct { uint64_t *h; size_t n, cap; } g_vt[VT_N];   /* handles per type, unordered */
static pthread_mutex_t g_vt_m = PTHREAD_MUTEX_INITIALIZER;

static void vt_add(int t, uint64_t h) {
    if (!h) return;
    pthread_mutex_lock(&g_vt_m);
    if (g_vt[t].n == g_vt[t].cap) {
        size_t c = g_vt[t].cap ? g_vt[t].cap * 2 : 64;
        uint64_t *p = (uint64_t *)realloc(g_vt[t].h, c * sizeof *p);
        if (!p) { pthread_mutex_unlock(&g_vt_m); return; }
        g_vt[t].h = p; g_vt[t].cap = c;
    }
    g_vt[t].h[g_vt[t].n++] = h;
    pthread_mutex_unlock(&g_vt_m);
}
static void vt_del(int t, uint64_t h) {
    pthread_mutex_lock(&g_vt_m);
    for (size_t i = g_vt[t].n; i-- > 0;)
        if (g_vt[t].h[i] == h) { g_vt[t].h[i] = g_vt[t].h[--g_vt[t].n]; break; }
    pthread_mutex_unlock(&g_vt_m);
}
/* the handle is read through `out` only after the call returned (the arguments of a call have no order) */
static int vt_made(int r, int t, const void *out) { if (r == VK_SUCCESS) vt_add(t, (uint64_t)*(const uintptr_t *)out); return r; }

#define VT_CREATE(fn, T, d, ci, a, o) vt_made(fn(d, ci, a, o), T, (o))
#define VT_DESTROY(fn, T, d, h, a) (vt_del(T, (uint64_t)(uintptr_t)(h)), fn(d, h, a))
#define vkCreateBuffer(d, ci, a, o)              VT_CREATE(vkCreateBuffer, VT_BUF, d, ci, a, o)
#define vkCreateImage(d, ci, a, o)               VT_CREATE(vkCreateImage, VT_IMG, d, ci, a, o)
#define vkCreateImageView(d, ci, a, o)           VT_CREATE(vkCreateImageView, VT_VIEW, d, ci, a, o)
#define vkAllocateMemory(d, ci, a, o)            VT_CREATE(vkAllocateMemory, VT_MEM, d, ci, a, o)
#define vkCreateSampler(d, ci, a, o)             VT_CREATE(vkCreateSampler, VT_SAMP, d, ci, a, o)
#define vkCreateFramebuffer(d, ci, a, o)         VT_CREATE(vkCreateFramebuffer, VT_FB, d, ci, a, o)
#define vkCreateRenderPass(d, ci, a, o)          VT_CREATE(vkCreateRenderPass, VT_RP, d, ci, a, o)
#define vkCreatePipelineLayout(d, ci, a, o)      VT_CREATE(vkCreatePipelineLayout, VT_PL, d, ci, a, o)
#define vkCreateDescriptorSetLayout(d, ci, a, o) VT_CREATE(vkCreateDescriptorSetLayout, VT_DSL, d, ci, a, o)
#define vkCreateDescriptorPool(d, ci, a, o)      VT_CREATE(vkCreateDescriptorPool, VT_DPOOL, d, ci, a, o)
#define vkCreateShaderModule(d, ci, a, o)        VT_CREATE(vkCreateShaderModule, VT_SHM, d, ci, a, o)
#define vkCreateFence(d, ci, a, o)               VT_CREATE(vkCreateFence, VT_FENCE, d, ci, a, o)
#define vkCreateSemaphore(d, ci, a, o)           VT_CREATE(vkCreateSemaphore, VT_SEM, d, ci, a, o)
#define vkCreateQueryPool(d, ci, a, o)           VT_CREATE(vkCreateQueryPool, VT_QP, d, ci, a, o)
#define vkCreateCommandPool(d, ci, a, o)         VT_CREATE(vkCreateCommandPool, VT_CP, d, ci, a, o)
/* one pipeline per call everywhere in the renderer */
#define vkCreateGraphicsPipelines(d, c, n, ci, a, o) vt_made(vkCreateGraphicsPipelines(d, c, n, ci, a, o), VT_PIPE, (o))
#define vkCreateComputePipelines(d, c, n, ci, a, o)  vt_made(vkCreateComputePipelines(d, c, n, ci, a, o), VT_PIPE, (o))
#define vkDestroyBuffer(d, h, a)              VT_DESTROY(vkDestroyBuffer, VT_BUF, d, h, a)
#define vkDestroyImage(d, h, a)               VT_DESTROY(vkDestroyImage, VT_IMG, d, h, a)
#define vkDestroyImageView(d, h, a)           VT_DESTROY(vkDestroyImageView, VT_VIEW, d, h, a)
#define vkFreeMemory(d, h, a)                 VT_DESTROY(vkFreeMemory, VT_MEM, d, h, a)
#define vkDestroySampler(d, h, a)             VT_DESTROY(vkDestroySampler, VT_SAMP, d, h, a)
#define vkDestroyFramebuffer(d, h, a)         VT_DESTROY(vkDestroyFramebuffer, VT_FB, d, h, a)
#define vkDestroyRenderPass(d, h, a)          VT_DESTROY(vkDestroyRenderPass, VT_RP, d, h, a)
#define vkDestroyPipelineLayout(d, h, a)      VT_DESTROY(vkDestroyPipelineLayout, VT_PL, d, h, a)
#define vkDestroyDescriptorSetLayout(d, h, a) VT_DESTROY(vkDestroyDescriptorSetLayout, VT_DSL, d, h, a)
#define vkDestroyDescriptorPool(d, h, a)      VT_DESTROY(vkDestroyDescriptorPool, VT_DPOOL, d, h, a)
#define vkDestroyShaderModule(d, h, a)        VT_DESTROY(vkDestroyShaderModule, VT_SHM, d, h, a)
#define vkDestroyFence(d, h, a)               VT_DESTROY(vkDestroyFence, VT_FENCE, d, h, a)
#define vkDestroySemaphore(d, h, a)           VT_DESTROY(vkDestroySemaphore, VT_SEM, d, h, a)
#define vkDestroyQueryPool(d, h, a)           VT_DESTROY(vkDestroyQueryPool, VT_QP, d, h, a)
#define vkDestroyCommandPool(d, h, a)         VT_DESTROY(vkDestroyCommandPool, VT_CP, d, h, a)
#define vkDestroyPipeline(d, h, a)            VT_DESTROY(vkDestroyPipeline, VT_PIPE, d, h, a)

/* Destroy whatever is left (the device must be idle), then forget it. Returns how many objects were still alive. */
static size_t vt_destroy_all(VkDevice dev) {
    size_t left = 0;
    for (int t = 0; t < VT_N; t++) {
        while (g_vt[t].n) {     /* each destroy call below removes the last entry */
            void *h = (void *)(uintptr_t)g_vt[t].h[g_vt[t].n - 1];
            left++;
            switch (t) {
            case VT_FB:    vkDestroyFramebuffer(dev, (VkFramebuffer)h, NULL); break;
            case VT_PIPE:  vkDestroyPipeline(dev, (VkPipeline)h, NULL); break;
            case VT_PL:    vkDestroyPipelineLayout(dev, (VkPipelineLayout)h, NULL); break;
            case VT_DSL:   vkDestroyDescriptorSetLayout(dev, (VkDescriptorSetLayout)h, NULL); break;
            case VT_DPOOL: vkDestroyDescriptorPool(dev, (VkDescriptorPool)h, NULL); break;
            case VT_SHM:   vkDestroyShaderModule(dev, (VkShaderModule)h, NULL); break;
            case VT_RP:    vkDestroyRenderPass(dev, (VkRenderPass)h, NULL); break;
            case VT_SAMP:  vkDestroySampler(dev, (VkSampler)h, NULL); break;
            case VT_VIEW:  vkDestroyImageView(dev, (VkImageView)h, NULL); break;
            case VT_IMG:   vkDestroyImage(dev, (VkImage)h, NULL); break;
            case VT_BUF:   vkDestroyBuffer(dev, (VkBuffer)h, NULL); break;
            case VT_MEM:   vkFreeMemory(dev, (VkDeviceMemory)h, NULL); break;
            case VT_FENCE: vkDestroyFence(dev, (VkFence)h, NULL); break;
            case VT_SEM:   vkDestroySemaphore(dev, (VkSemaphore)h, NULL); break;
            case VT_QP:    vkDestroyQueryPool(dev, (VkQueryPool)h, NULL); break;
            case VT_CP:    vkDestroyCommandPool(dev, (VkCommandPool)h, NULL); break;
            }
        }
        free(g_vt[t].h); g_vt[t].h = NULL; g_vt[t].cap = 0;
    }
    return left;
}
#endif
