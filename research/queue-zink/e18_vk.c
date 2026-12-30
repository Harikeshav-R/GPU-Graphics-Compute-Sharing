/* E18 test-only fake Vulkan: E17's (staged unchanged as e17_vk_base.c) with a
 * CUDA-launch extension, feature and configurable queue families, plus a record
 * of the VkDeviceCreateInfo. It reads only that structure and its own scenario,
 * never Mesa or E18 state. vkCreateDevice still always fails.
 */
/* The rename precedes E17's header, so the base keeps a prototype. */
#define e17_dl_get_proc e17_base_get_proc
#include "e17_vk_base.c"
#undef e17_dl_get_proc

#include "e18_synth.h"

#include <stddef.h>

__attribute__((visibility("default"))) util_dl_proc
e17_dl_get_proc(struct util_dl_library *lib, const char *sym);

struct e18_scenario e18_scn = {
   .ext = true,
   .ext_revision = VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION,
   .feature = true,
   .bda = true,
};
struct e18_counts e18_n = {.cuda_position = -1};

/* Set by Zink's own feature query; E18's queries all come later. */
static bool zink_queried;

#define CUDA_FEATURES VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV

static VKAPI_ATTR VkResult VKAPI_CALL
e18_device_extensions(VkPhysicalDevice pdev, const char *layer, uint32_t *count,
                      VkExtensionProperties *out)
{
   /* One base call per call, so that E17's gate_ext stays exact. */
   VkExtensionProperties list[E18_MAX_NAMES];
   uint32_t n = E18_MAX_NAMES - 1;
   (void)device_extensions(pdev, layer, &n, list);
   if (e18_scn.ext) {
      memset(&list[n], 0, sizeof(list[n]));
      strcpy(list[n].extensionName, VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME);
      list[n++].specVersion = e18_scn.ext_revision;
   }

   if (zink_queried && e17_n.enum_pdev < 4) {
      e18_n.ext_queries++;
      if (e18_scn.ext_fault == (out ? E18_EXT_FILL_FAILS : E18_EXT_COUNT_FAILS))
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      if (out && e18_scn.ext_fault == E18_EXT_FILL_SHRINKS)
         n--;
   }
   return reply(count, out, list, n, sizeof(list[0]));
}

static VKAPI_ATTR void VKAPI_CALL
e18_features2(VkPhysicalDevice pdev, VkPhysicalDeviceFeatures2 *out)
{
   VkBaseOutStructure *first = out->pNext;
   if (first && !first->pNext && first->sType == CUDA_FEATURES) {
      check_pdev(pdev);
      e18_n.feature_queries++;
      ((VkPhysicalDeviceCudaKernelLaunchFeaturesNV *)(void *)first)
         ->cudaKernelLaunchFeatures = e18_scn.feature;
      return;
   }

   features2(pdev, out);
   zink_queried = true;
   /* Sentinels beyond E17's two: Zink must hand each on unchanged. */
   out->features.samplerAnisotropy = VK_TRUE;
   for (VkBaseOutStructure *s = first; s; s = s->pNext) {
      switch (s->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
         ((VkPhysicalDeviceVulkan11Features *)(void *)s)->shaderDrawParameters = VK_TRUE;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
         ((VkPhysicalDeviceVulkan12Features *)(void *)s)->bufferDeviceAddress = e18_scn.bda;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
         ((VkPhysicalDeviceVulkan13Features *)(void *)s)->synchronization2 = VK_TRUE;
         break;
      default:
         if (s->sType == CUDA_FEATURES)
            e18_n.bad_query++;
         break;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
e18_queue_families(VkPhysicalDevice pdev, uint32_t *count,
                   VkQueueFamilyProperties *out)
{
   e18_n.family_queries += zink_queried;
   if (!e18_scn.n_families) {
      queue_families(pdev, count, out);
      return;
   }
   check_pdev(pdev);
   VkQueueFamilyProperties list[E18_MAX_FAMILIES] = {0};
   for (uint32_t i = 0; i < e18_scn.n_families; i++) {
      list[i].queueFlags = e18_scn.families[i].flags;
      list[i].queueCount = e18_scn.families[i].count;
   }
   (void)reply(count, out, list, e18_scn.n_families, sizeof(list[0]));
}

/* The bools from member `first` to member `last` equal those of `want`. */
#define SAME(type, got, want, first, last)                                \
   (!memcmp((const char *)(got) + offsetof(type, first),                  \
            (const char *)&(want) + offsetof(type, first),                \
            offsetof(type, last) + sizeof(VkBool32) - offsetof(type, first)))

static void
record_chain(const VkDeviceCreateInfo *info)
{
   static const VkStructureType zink[] = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
   };
   const VkPhysicalDeviceFeatures2 want2 = {.features.samplerAnisotropy = VK_TRUE};
   const VkPhysicalDeviceVulkan11Features want11 = {.shaderDrawParameters = VK_TRUE};
   const VkPhysicalDeviceVulkan12Features want12 = {
      .timelineSemaphore = VK_TRUE,
      .imagelessFramebuffer = VK_TRUE,
      .bufferDeviceAddress = e18_scn.bda,
   };
   const VkPhysicalDeviceVulkan13Features want13 = {.synchronization2 = VK_TRUE};

   unsigned position = 0, others = 0;
   bool chain_ok = true, exact = true;
   e18_n.cuda_structs = 0;
   e18_n.cuda_position = -1;
   e18_n.cuda_value = 0;
   e18_n.vulkan12_structs = 0;
   e18_n.bda_value = 0;
   const VkBaseInStructure *s = info->pNext;
   for (; s && position < E18_RECORD_CHAIN; s = s->pNext, position++) {
      e18_n.chain[position] = s->sType;
      if (s->sType == CUDA_FEATURES) {
         if (!e18_n.cuda_structs++) {
            e18_n.cuda_position = (int)position;
            e18_n.cuda_value =
               ((const VkPhysicalDeviceCudaKernelLaunchFeaturesNV *)(const void *)s)
                  ->cudaKernelLaunchFeatures;
         }
         continue;
      }
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
         e18_n.vulkan12_structs++;
         e18_n.bda_value =
            ((const VkPhysicalDeviceVulkan12Features *)(const void *)s)
               ->bufferDeviceAddress;
      }
      if (others >= LEN(zink) || s->sType != zink[others++]) {
         chain_ok = false;
         continue;
      }
      switch (s->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2:
         exact &= SAME(VkPhysicalDeviceFeatures2, s, want2,
                       features.robustBufferAccess, features.inheritedQueries);
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
         exact &= SAME(VkPhysicalDeviceVulkan11Features, s, want11,
                       storageBuffer16BitAccess, shaderDrawParameters);
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
         exact &= SAME(VkPhysicalDeviceVulkan12Features, s, want12,
                       samplerMirrorClampToEdge, subgroupBroadcastDynamicId);
         break;
      default:
         exact &= SAME(VkPhysicalDeviceVulkan13Features, s, want13,
                       robustImageAccess, maintenance4);
         break;
      }
   }
   e18_n.chain_length = position;
   e18_n.chain_complete = !s;
   e18_n.zink_chain_ok = chain_ok && others == LEN(zink) && !s;
   e18_n.features_exact = exact;
}

static VKAPI_ATTR VkResult VKAPI_CALL
e18_create_device(VkPhysicalDevice pdev, const VkDeviceCreateInfo *info,
                  const VkAllocationCallbacks *alloc, VkDevice *out)
{
   if (info) {
      e18_n.device_match = pdev == PDEV(0);
      e18_n.enabled_features_null = !info->pEnabledFeatures;
      e18_n.header_ok = !info->flags && !info->enabledLayerCount &&
                        !info->pEnabledFeatures;

      e18_n.queue_infos = info->queueCreateInfoCount;
      e18_n.queues_ok = info->queueCreateInfoCount <= E18_MAX_QUEUE_INFOS;
      for (uint32_t i = 0;
           i < info->queueCreateInfoCount && i < E18_MAX_QUEUE_INFOS; i++) {
         const VkDeviceQueueCreateInfo *q = &info->pQueueCreateInfos[i];
         e18_n.queue_family[i] = q->queueFamilyIndex;
         e18_n.queue_count[i] = q->queueCount;
         e18_n.queue_flags[i] = q->flags;
         /* This library is not sanitizer-instrumented, so a short array would
          * go unnoticed: read no further than the case expects. Any other
          * queueCount fails the case's count check. */
         uint32_t read = 0;
         while (q->pQueuePriorities && read < q->queueCount &&
                read < e18_scn.expected_queue_count[i] &&
                read < E18_MAX_PRIORITIES) {
            e18_n.priorities[i][read] = q->pQueuePriorities[read];
            read++;
         }
         e18_n.priorities_read[i] = read;
         e18_n.queues_ok &=
            q->sType == VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO && !q->flags &&
            !q->pNext && q->pQueuePriorities &&
            q->queueCount <= E18_MAX_PRIORITIES;
         for (uint32_t j = 0; j < read; j++)
            e18_n.queues_ok &= e18_n.priorities[i][j] == 0.0f;
      }

      e18_n.n_names = info->enabledExtensionCount;
      e18_n.cuda_names = 0;
      for (uint32_t i = 0; i < info->enabledExtensionCount; i++) {
         const char *name = info->ppEnabledExtensionNames[i];
         e18_n.cuda_names += !strcmp(name, VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME);
         if (i < E18_MAX_NAMES)
            strncpy(e18_n.names[i], name, sizeof(e18_n.names[i]) - 1);
      }

      record_chain(info);
   }
   return create_device(pdev, info, alloc, out);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
e18_get_instance_proc(VkInstance instance, const char *name)
{
   const PFN_vkVoidFunction base = get_instance_proc(instance, name);
   if (!base)
      return NULL;
   if (!strcmp(name, "vkEnumerateDeviceExtensionProperties"))
      return (PFN_vkVoidFunction)e18_device_extensions;
   if (!strcmp(name, "vkGetPhysicalDeviceFeatures2"))
      return (PFN_vkVoidFunction)e18_features2;
   if (!strcmp(name, "vkGetPhysicalDeviceQueueFamilyProperties"))
      return (PFN_vkVoidFunction)e18_queue_families;
   if (!strcmp(name, "vkCreateDevice"))
      return (PFN_vkVoidFunction)e18_create_device;
   return base;
}

util_dl_proc
e17_dl_get_proc(struct util_dl_library *lib, const char *sym)
{
   const util_dl_proc base = e17_base_get_proc(lib, sym);
   return strcmp(sym, "vkGetInstanceProcAddr")
             ? base
             : (util_dl_proc)e18_get_instance_proc;
}
