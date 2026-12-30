/* E18 request for a compute-only queue and VK_NV_cuda_kernel_launch on the
 * device that Zink creates.
 *
 * e18_prepare() only builds a VkDeviceCreateInfo; creation still goes through
 * e16_create(). It never modifies its input, keeps no state and logs nothing.
 */
#ifndef E18_QUEUE_H
#define E18_QUEUE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

/* Zink asks for at most two families; one more may be added. */
#define E18_MAX_QUEUE_INFOS 3u
#define E18_MAX_ENABLED_EXTENSIONS 256u
#define E18_MAX_FAMILIES 32u
/* A cyclic chain exceeds this. */
#define E18_MAX_CHAIN 256u
#define E18_MAX_DEVICE_EXTENSIONS 4096u

enum e18_mode { E18_OFF, E18_ON, E18_INVALID };

struct e18_dispatch {
   PFN_vkEnumerateDeviceExtensionProperties extensions;
   PFN_vkGetPhysicalDeviceFeatures2 features;
   PFN_vkGetPhysicalDeviceQueueFamilyProperties families;
};

/* info points into this struct and into the base create info: both must stay
 * alive and unmoved while info is in use. family and index name the added
 * queue. */
struct e18_plan {
   VkDeviceCreateInfo info;
   VkPhysicalDeviceCudaKernelLaunchFeaturesNV cuda;
   VkDeviceQueueCreateInfo queues[E18_MAX_QUEUE_INFOS];
   float priorities[2];
   const char *names[E18_MAX_ENABLED_EXTENSIONS];
   uint32_t family, index;
};

/* The environment value: unset is off and only "1" is on. */
static inline enum e18_mode e18_mode(const char *env)
{
   if (!env)
      return E18_OFF;
   return strcmp(env, "1") == 0 ? E18_ON : E18_INVALID;
}

static inline bool e18_base_allowed(const VkDeviceCreateInfo *base)
{
   const uint32_t queues = base->queueCreateInfoCount;
   const uint32_t names = base->enabledExtensionCount;

   /* one slot stays free for each addition */
   if (queues < 1 || queues >= E18_MAX_QUEUE_INFOS || !base->pQueueCreateInfos ||
       names >= E18_MAX_ENABLED_EXTENSIONS ||
       (names && !base->ppEnabledExtensionNames))
      return false;

   for (uint32_t i = 0; i < queues; i++) {
      const VkDeviceQueueCreateInfo *q = &base->pQueueCreateInfos[i];
      if (q->sType != VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO || q->pNext ||
          q->flags || q->queueCount != 1 || !q->pQueuePriorities)
         return false;
      for (uint32_t j = 0; j < i; j++) {
         if (base->pQueueCreateInfos[j].queueFamilyIndex == q->queueFamilyIndex)
            return false;
      }
   }

   for (uint32_t i = 0; i < names; i++) {
      if (!base->ppEnabledExtensionNames[i])
         return false;
   }
   return true;
}

/* bufferDeviceAddress must already be on, through VkPhysicalDeviceVulkan12Features
 * alone, and nothing may have requested the CUDA feature. */
static inline bool e18_features_allowed(const void *pnext)
{
   const VkBaseInStructure *s = (const VkBaseInStructure *)pnext;
   unsigned vulkan12 = 0;

   for (unsigned n = 0; s; s = s->pNext, n++) {
      if (n == E18_MAX_CHAIN)
         return false;
      switch (s->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT:
         return false;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
         if (((const VkPhysicalDeviceVulkan12Features *)s)->bufferDeviceAddress != VK_TRUE)
            return false;
         vulkan12++;
         break;
      default:
         break;
      }
   }
   return vulkan12 == 1;
}

/* Advertised exactly once, at the revision the headers describe. */
static inline bool e18_has_extension(const struct e18_dispatch *api,
                                     VkPhysicalDevice pdev)
{
   uint32_t count = 0;
   if (api->extensions(pdev, NULL, &count, NULL) != VK_SUCCESS ||
       count == 0 || count > E18_MAX_DEVICE_EXTENSIONS)
      return false;

   VkExtensionProperties *list =
      (VkExtensionProperties *)calloc(count, sizeof(*list));
   if (!list)
      return false;

   const uint32_t expected = count;
   unsigned found = 0;
   bool revision = false;
   if (api->extensions(pdev, NULL, &count, list) == VK_SUCCESS &&
       count == expected) {
      for (uint32_t i = 0; i < count; i++) {
         if (strncmp(list[i].extensionName,
                     VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME,
                     VK_MAX_EXTENSION_NAME_SIZE) == 0) {
            found++;
            revision = list[i].specVersion == VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION;
         }
      }
   }
   free(list);
   return found == 1 && revision;
}

/* The first compute-only family with a queue left over after base's requests.
 * Fills in the plan's queue list, family and index. */
static inline bool e18_add_queue(const struct e18_dispatch *api,
                                 VkPhysicalDevice pdev,
                                 const VkDeviceCreateInfo *base,
                                 struct e18_plan *plan)
{
   uint32_t count = 0;
   api->families(pdev, &count, NULL);
   if (count == 0 || count > E18_MAX_FAMILIES)
      return false;

   VkQueueFamilyProperties families[E18_MAX_FAMILIES];
   memset(families, 0, sizeof(families));
   const uint32_t expected = count;
   api->families(pdev, &count, families);
   if (count != expected)
      return false;

   const uint32_t queues = base->queueCreateInfoCount;
   for (uint32_t i = 0; i < queues; i++) {
      plan->queues[i] = base->pQueueCreateInfos[i];
      const uint32_t family = plan->queues[i].queueFamilyIndex;
      /* base is Zink's graphics family, then its sparse one if different.
       * Zink falls back to family 0 when none has graphics: refuse that. */
      const VkQueueFlags needed = i ? VK_QUEUE_SPARSE_BINDING_BIT : VK_QUEUE_GRAPHICS_BIT;
      if (family >= count || families[family].queueCount < 1 ||
          !(families[family].queueFlags & needed))
         return false;
   }

   for (uint32_t family = 0; family < count; family++) {
      const VkQueueFlags flags = families[family].queueFlags;
      if (!(flags & VK_QUEUE_COMPUTE_BIT) || (flags & VK_QUEUE_GRAPHICS_BIT))
         continue;

      uint32_t slot = 0;
      while (slot < queues && plan->queues[slot].queueFamilyIndex != family)
         slot++;
      const uint32_t index = slot < queues ? plan->queues[slot].queueCount : 0;
      if (index >= families[family].queueCount)
         continue;

      /* the same priority as base's first queue, for old and new alike */
      plan->priorities[0] = plan->priorities[1] = plan->queues[0].pQueuePriorities[0];
      if (slot == queues) {
         plan->queues[slot].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
         plan->queues[slot].queueFamilyIndex = family;
         plan->info.queueCreateInfoCount = queues + 1;
      }
      plan->queues[slot].queueCount = index + 1;
      plan->queues[slot].pQueuePriorities = plan->priorities;
      plan->family = family;
      plan->index = index;
      return true;
   }
   return false;
}

/* False means no device may be created. */
static inline bool e18_prepare(const struct e18_dispatch *api,
                               VkPhysicalDevice pdev,
                               const VkDeviceCreateInfo *base,
                               struct e18_plan *plan)
{
   if (!api || !api->extensions || !api->features || !api->families || !pdev ||
       !base || !plan || !e18_base_allowed(base) ||
       !e18_features_allowed(base->pNext) || !e18_has_extension(api, pdev))
      return false;

   memset(plan, 0, sizeof(*plan));
   plan->cuda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV;

   VkPhysicalDeviceFeatures2 query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &plan->cuda,
   };
   api->features(pdev, &query);
   if (plan->cuda.cudaKernelLaunchFeatures != VK_TRUE)
      return false;

   plan->info = *base;
   if (!e18_add_queue(api, pdev, base, plan))
      return false;
   plan->info.pQueueCreateInfos = plan->queues;

   /* head of the chain; base's structures follow untouched */
   plan->cuda.pNext = (void *)base->pNext;
   plan->info.pNext = &plan->cuda;

   uint32_t names = 0;
   bool listed = false;
   for (; names < base->enabledExtensionCount; names++) {
      plan->names[names] = base->ppEnabledExtensionNames[names];
      listed |= strcmp(plan->names[names], VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME) == 0;
   }
   if (!listed)
      plan->names[names++] = VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME;
   plan->info.ppEnabledExtensionNames = plan->names;
   plan->info.enabledExtensionCount = names;
   return true;
}

/* The queue's handle on an already created device. */
static inline VkQueue e18_queue(PFN_vkGetDeviceQueue get, VkDevice device,
                                uint32_t family, uint32_t index)
{
   VkQueue queue = VK_NULL_HANDLE;
   if (get && device)
      get(device, family, index, &queue);
   return queue;
}

#endif /* E18_QUEUE_H */
