/* What the direct present (src/vk_present_impl.h) needs on top of vk_mini.h: the window-system
 * integration (surface, swapchain) and a few transfer calls. Same rule as vk_mini.h: the Khronos
 * Vulkan 1.0 C ABI, written out so the build needs no vulkan-headers package. The values are the
 * registry's (VK_KHR_surface, VK_KHR_swapchain). */
#ifndef PSPRECOMP_VK_WSI_H
#define PSPRECOMP_VK_WSI_H

#include "vk_mini.h"

VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSurfaceKHR)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSwapchainKHR)

/* Enum values the mini header does not list. They are plain integers on purpose: VkResult,
 * VkImageLayout and VkStructureType here are enums, and C converts freely. */
#define VK_SUBOPTIMAL_KHR                  1000001003
#define VK_ERROR_OUT_OF_DATE_KHR           (-1000001004)
#define VK_ERROR_SURFACE_LOST_KHR          (-1000000000)
#define VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO       9
#define VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR   1000001000
#define VK_STRUCTURE_TYPE_PRESENT_INFO_KHR            1000001001
#define VK_IMAGE_LAYOUT_PRESENT_SRC_KHR    1000001002
#define VK_FORMAT_B8G8R8A8_UNORM           44
#define VK_FORMAT_B8G8R8A8_SRGB            50
#define VK_FORMAT_R8G8B8A8_SRGB            43
#define VK_FENCE_CREATE_SIGNALED_BIT       0x00000001U
#define VK_PRESENT_MODE_IMMEDIATE_KHR      0
#define VK_PRESENT_MODE_MAILBOX_KHR        1
#define VK_PRESENT_MODE_FIFO_KHR           2
#define VK_COLOR_SPACE_SRGB_NONLINEAR_KHR  0
#define VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR 0x00000001U
#define VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR  0x00000001U
#define VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR 0x00000008U
#define VK_PIPELINE_STAGE_ALL_COMMANDS_BIT 0x00010000U
#define VK_ACCESS_MEMORY_READ_BIT          0x00008000U

/* VK_KHR_present_id / VK_KHR_present_wait (a diagnostic: EMOTIONALSENSE_PRESENT_WAIT=1 times when the screen showed each present) */
#define VK_STRUCTURE_TYPE_PRESENT_ID_KHR                       1000294000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR   1000294001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR 1000248000
typedef struct VkPresentIdKHR { VkStructureType sType; const void *pNext; uint32_t swapchainCount; const uint64_t *pPresentIds; } VkPresentIdKHR;
typedef struct VkPhysicalDevicePresentIdFeaturesKHR { VkStructureType sType; void *pNext; VkBool32 presentId; } VkPhysicalDevicePresentIdFeaturesKHR;
typedef struct VkPhysicalDevicePresentWaitFeaturesKHR { VkStructureType sType; void *pNext; VkBool32 presentWait; } VkPhysicalDevicePresentWaitFeaturesKHR;
typedef VkResult (VKAPI_PTR *PFN_vkWaitForPresentKHR)(VkDevice, VkSwapchainKHR, uint64_t, uint64_t);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice, const char*);

typedef struct VkSemaphoreCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
} VkSemaphoreCreateInfo;

typedef struct VkSurfaceCapabilitiesKHR {
    uint32_t   minImageCount;
    uint32_t   maxImageCount;
    VkExtent2D currentExtent;
    VkExtent2D minImageExtent;
    VkExtent2D maxImageExtent;
    uint32_t   maxImageArrayLayers;
    VkFlags    supportedTransforms;
    VkFlags    currentTransform;
    VkFlags    supportedCompositeAlpha;
    VkFlags    supportedUsageFlags;
} VkSurfaceCapabilitiesKHR;

typedef struct VkSurfaceFormatKHR {
    VkFormat format;
    int32_t  colorSpace;
} VkSurfaceFormatKHR;

typedef struct VkSwapchainCreateInfoKHR {
    VkStructureType  sType;
    const void*      pNext;
    VkFlags          flags;
    VkSurfaceKHR     surface;
    uint32_t         minImageCount;
    VkFormat         imageFormat;
    int32_t          imageColorSpace;
    VkExtent2D       imageExtent;
    uint32_t         imageArrayLayers;
    VkFlags          imageUsage;
    VkSharingMode    imageSharingMode;
    uint32_t         queueFamilyIndexCount;
    const uint32_t*  pQueueFamilyIndices;
    VkFlags          preTransform;
    VkFlags          compositeAlpha;
    int32_t          presentMode;
    VkBool32         clipped;
    VkSwapchainKHR   oldSwapchain;
} VkSwapchainCreateInfoKHR;

typedef struct VkPresentInfoKHR {
    VkStructureType        sType;
    const void*            pNext;
    uint32_t               waitSemaphoreCount;
    const VkSemaphore*     pWaitSemaphores;
    uint32_t               swapchainCount;
    const VkSwapchainKHR*  pSwapchains;
    const uint32_t*        pImageIndices;
    VkResult*              pResults;
} VkPresentInfoKHR;

typedef struct VkImageBlit {
    VkImageSubresourceLayers srcSubresource;
    VkOffset3D               srcOffsets[2];
    VkImageSubresourceLayers dstSubresource;
    VkOffset3D               dstOffsets[2];
} VkImageBlit;

typedef struct VkImageCopy {
    VkImageSubresourceLayers srcSubresource;
    VkOffset3D               srcOffset;
    VkImageSubresourceLayers dstSubresource;
    VkOffset3D               dstOffset;
    VkExtent3D               extent;
} VkImageCopy;

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR void     VKAPI_CALL vkDestroySurfaceKHR(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkSurfaceFormatKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, int32_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSwapchainKHR(VkDevice, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*);
VKAPI_ATTR void     VKAPI_CALL vkDestroySwapchainKHR(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetSwapchainImagesKHR(VkDevice, VkSwapchainKHR, uint32_t*, VkImage*);
VKAPI_ATTR VkResult VKAPI_CALL vkAcquireNextImageKHR(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkQueuePresentKHR(VkQueue, const VkPresentInfoKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore*);
VKAPI_ATTR void     VKAPI_CALL vkDestroySemaphore(VkDevice, VkSemaphore, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL vkDestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL vkDestroyFramebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL vkDestroyRenderPass(VkDevice, VkRenderPass, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL vkDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL vkDestroyBuffer(VkDevice, VkBuffer, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL vkCmdBlitImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter);
VKAPI_ATTR void     VKAPI_CALL vkCmdCopyImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageCopy*);
VKAPI_ATTR void     VKAPI_CALL vkCmdClearColorImage(VkCommandBuffer, VkImage, VkImageLayout, const VkClearColorValue*, uint32_t, const VkImageSubresourceRange*);

#endif /* PSPRECOMP_VK_WSI_H */
