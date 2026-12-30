/* E17 test-only fake Vulkan, reached through the e17_dl_* stand-ins for
 * util_dl_*. No loader, driver or device is involved, every identity is
 * invented, and vkCreateDevice never succeeds. */
#include "e17_synth.h"

#include <string.h>

#define LEN(a) (sizeof(a) / sizeof((a)[0]))
#define BAD_IF(cond) (e17_n.bad_args += (cond) ? 1 : 0)

/* Handles are opaque pointers; these only need distinct addresses. */
static char obj_lib, obj_instance, obj_stale, obj_pdev[9];
#define LIB ((struct util_dl_library *)&obj_lib)
#define INSTANCE ((VkInstance)(void *)&obj_instance)
#define STALE_INSTANCE ((VkInstance)(void *)&obj_stale)
#define PDEV(i) ((VkPhysicalDevice)(void *)&obj_pdev[i])
#define SWAPPED PDEV(LEN(obj_pdev) - 1)

/* E16 must refuse a swapped handle before asking anything about it. */
static void
check_pdev(VkPhysicalDevice pdev)
{
   BAD_IF(pdev != PDEV(0));
}

/* The two-call enumeration protocol over a fixed array. */
static VkResult
reply(uint32_t *count, void *out, const void *items, uint32_t n, size_t size)
{
   if (!out) {
      *count = n;
      return VK_SUCCESS;
   }
   const uint32_t copied = *count < n ? *count : n;
   if (copied)
      memcpy(out, items, copied * size);
   *count = copied;
   return copied < n ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
instance_version(uint32_t *version)
{
   *version = VK_API_VERSION_1_3;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
instance_extensions(const char *layer, uint32_t *count, VkExtensionProperties *out)
{
   static const VkExtensionProperties list[] = {
      {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 1},
   };
   BAD_IF(layer != NULL);
   return reply(count, out, list, LEN(list), sizeof(list[0]));
}

static VKAPI_ATTR VkResult VKAPI_CALL
instance_layers(uint32_t *count, VkLayerProperties *out)
{
   return reply(count, out, NULL, 0, sizeof(*out));
}

static VKAPI_ATTR VkResult VKAPI_CALL
create_instance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc,
                VkInstance *out)
{
   BAD_IF(!info || alloc || info->enabledLayerCount);
   e17_n.create_instance++;
   /* The output is undefined on failure: leave a handle nobody may destroy. */
   *out = e17_scn.create_instance == VK_SUCCESS ? INSTANCE : STALE_INSTANCE;
   return e17_scn.create_instance;
}

static VKAPI_ATTR void VKAPI_CALL
destroy_instance(VkInstance instance, const VkAllocationCallbacks *alloc)
{
   BAD_IF(instance != INSTANCE || alloc);
   e17_n.destroy_instance++;
}

static VKAPI_ATTR VkResult VKAPI_CALL
enumerate_physical_devices(VkInstance instance, uint32_t *count, VkPhysicalDevice *out)
{
   BAD_IF(instance != INSTANCE);
   const bool late = ++e17_n.enum_pdev >= 3;
   uint32_t n = late && e17_scn.pdev_count_late ? e17_scn.pdev_count_late
                                                : e17_scn.pdev_count;
   VkPhysicalDevice list[LEN(obj_pdev) - 1];
   if (n > LEN(list)) {
      e17_n.bad_args++;
      n = LEN(list);
   }
   for (uint32_t i = 0; i < n; i++)
      list[i] = PDEV(i);
   if (late && e17_scn.pdev_swap_late)
      list[0] = SWAPPED;
   return reply(count, out, list, n, sizeof(list[0]));
}

static VKAPI_ATTR VkResult VKAPI_CALL
device_extensions(VkPhysicalDevice pdev, const char *layer, uint32_t *count,
                  VkExtensionProperties *out)
{
   /* What Zink requires before vkCreateDevice; the DRM one stays last. */
   static const VkExtensionProperties list[] = {
      {VK_KHR_MAINTENANCE_1_EXTENSION_NAME, 1},
      {VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME, 1},
      {VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME, 1},
      {VK_KHR_DESCRIPTOR_UPDATE_TEMPLATE_EXTENSION_NAME, 1},
      {VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME, 1},
      {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, 1},
      {VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME, 1},
   };
   check_pdev(pdev);
   BAD_IF(layer != NULL);
   /* Zink's own queries end before the gate's second enumeration pair. */
   e17_n.gate_ext += e17_n.enum_pdev >= 4;
   return reply(count, out, list, LEN(list) - (e17_scn.drm_ext ? 0 : 1),
                sizeof(list[0]));
}

static void
fill_properties(VkPhysicalDeviceProperties *p)
{
   memset(p, 0, sizeof(*p));
   p->apiVersion = VK_API_VERSION_1_3;
   p->vendorID = e17_scn.vendor_id;
   p->deviceType = e17_scn.device_type;
   strncpy(p->deviceName, e17_scn.device_name, sizeof(p->deviceName) - 1);
}

static VKAPI_ATTR void VKAPI_CALL
properties(VkPhysicalDevice pdev, VkPhysicalDeviceProperties *out)
{
   check_pdev(pdev);
   fill_properties(out);
}

static VKAPI_ATTR void VKAPI_CALL
properties2(VkPhysicalDevice pdev, VkPhysicalDeviceProperties2 *out)
{
   check_pdev(pdev);
   fill_properties(&out->properties);

   /* Only the E16 gate asks with exactly ID -> Driver -> DRM. */
   const VkBaseOutStructure *a = out->pNext;
   const VkBaseOutStructure *b = a ? a->pNext : NULL;
   const VkBaseOutStructure *c = b ? b->pNext : NULL;
   if (c && !c->pNext &&
       a->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES &&
       b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES &&
       c->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT)
      e17_n.gate_props++;

   for (VkBaseOutStructure *s = out->pNext; s; s = s->pNext) {
      switch (s->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
         VkPhysicalDeviceIDProperties *id = (void *)s;
         memcpy(id->deviceUUID, e17_scn.uuid, VK_UUID_SIZE);
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES:
         ((VkPhysicalDeviceDriverProperties *)(void *)s)->driverID = e17_scn.driver_id;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES:
         ((VkPhysicalDeviceVulkan12Properties *)(void *)s)->driverID = e17_scn.driver_id;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT: {
         VkPhysicalDeviceDrmPropertiesEXT *drm = (void *)s;
         drm->hasRender = e17_scn.drm_has_render;
         drm->renderMajor = e17_scn.drm_render_major;
         drm->renderMinor = e17_scn.drm_render_minor;
         break;
      }
      default:
         break;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
features(VkPhysicalDevice pdev, VkPhysicalDeviceFeatures *out)
{
   check_pdev(pdev);
   memset(out, 0, sizeof(*out));
}

static VKAPI_ATTR void VKAPI_CALL
features2(VkPhysicalDevice pdev, VkPhysicalDeviceFeatures2 *out)
{
   features(pdev, &out->features);
   for (VkBaseOutStructure *s = out->pNext; s; s = s->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
         VkPhysicalDeviceVulkan12Features *f = (void *)s;
         f->timelineSemaphore = VK_TRUE;
         f->imagelessFramebuffer = VK_TRUE;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
memory_properties(VkPhysicalDevice pdev, VkPhysicalDeviceMemoryProperties *out)
{
   /* Every heap Zink asserts on has a type. */
   static const VkMemoryPropertyFlags types[] = {
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
         VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
   };
   check_pdev(pdev);
   memset(out, 0, sizeof(*out));
   out->memoryHeapCount = 1;
   out->memoryHeaps[0].size = 1u << 30;
   out->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
   out->memoryTypeCount = LEN(types);
   for (uint32_t i = 0; i < LEN(types); i++)
      out->memoryTypes[i].propertyFlags = types[i];
}

static VKAPI_ATTR void VKAPI_CALL
queue_families(VkPhysicalDevice pdev, uint32_t *count, VkQueueFamilyProperties *out)
{
   static const VkQueueFamilyProperties family = {
      .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queueCount = 1,
   };
   check_pdev(pdev);
   (void)reply(count, out, &family, 1, sizeof(family));
}

static VKAPI_ATTR void VKAPI_CALL
format_properties(VkPhysicalDevice pdev, VkFormat format, VkFormatProperties *out)
{
   (void)format;
   check_pdev(pdev);
   memset(out, 0, sizeof(*out));
}

/* The terminal point: record the call and always refuse. */
static VKAPI_ATTR VkResult VKAPI_CALL
create_device(VkPhysicalDevice pdev, const VkDeviceCreateInfo *info,
              const VkAllocationCallbacks *alloc, VkDevice *out)
{
   e17_n.create_device++;
   e17_n.create_pdev_ok += pdev == PDEV(0);
   BAD_IF(!info || alloc || !out ||
          info->sType != VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO ||
          !info->queueCreateInfoCount || !info->enabledExtensionCount);
   for (const VkBaseInStructure *s = info ? info->pNext : NULL; s; s = s->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO) {
         e17_n.device_group++;
         break;
      }
   }
   return VK_ERROR_INITIALIZATION_FAILED;
}

/* Present because Zink requires the symbol; no device ever exists. */
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
get_device_proc(VkDevice device, const char *name)
{
   (void)device;
   (void)name;
   e17_n.bad_args++;
   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
get_instance_proc(VkInstance instance, const char *name)
{
#define ENTRY(vk, fn) {"vk" #vk, (PFN_vkVoidFunction)fn}
   static const struct {
      const char *name;
      PFN_vkVoidFunction fn;
   } global[] = {
      ENTRY(EnumerateInstanceVersion, instance_version),
      ENTRY(EnumerateInstanceExtensionProperties, instance_extensions),
      ENTRY(EnumerateInstanceLayerProperties, instance_layers),
      ENTRY(CreateInstance, create_instance),
   }, per_instance[] = {
      ENTRY(DestroyInstance, destroy_instance),
      ENTRY(EnumeratePhysicalDevices, enumerate_physical_devices),
      ENTRY(EnumerateDeviceExtensionProperties, device_extensions),
      ENTRY(GetPhysicalDeviceProperties, properties),
      ENTRY(GetPhysicalDeviceProperties2, properties2),
      ENTRY(GetPhysicalDeviceFeatures, features),
      ENTRY(GetPhysicalDeviceFeatures2, features2),
      ENTRY(GetPhysicalDeviceMemoryProperties, memory_properties),
      ENTRY(GetPhysicalDeviceQueueFamilyProperties, queue_families),
      ENTRY(GetPhysicalDeviceFormatProperties, format_properties),
      ENTRY(CreateDevice, create_device),
      ENTRY(GetDeviceProcAddr, get_device_proc),
   };
#undef ENTRY

   BAD_IF(instance && instance != INSTANCE);
   if (!instance) {
      for (size_t i = 0; i < LEN(global); i++)
         if (!strcmp(name, global[i].name))
            return global[i].fn;
   } else {
      for (size_t i = 0; i < LEN(per_instance); i++)
         if (!strcmp(name, per_instance[i].name))
            return per_instance[i].fn;
   }
   return NULL;
}

struct util_dl_library *
e17_dl_open(const char *name)
{
   e17_n.dl_open++;
   if (!name || strcmp(name, "libvulkan.so.1")) {
      e17_n.bad_args++;
      return NULL;
   }
   return LIB;
}

util_dl_proc
e17_dl_get_proc(struct util_dl_library *lib, const char *sym)
{
   BAD_IF(lib != LIB);
   if (!strcmp(sym, "vkGetInstanceProcAddr"))
      return (util_dl_proc)get_instance_proc;
   if (!strcmp(sym, "vkGetDeviceProcAddr"))
      return (util_dl_proc)get_device_proc;
   e17_n.bad_args++;
   return NULL;
}

void
e17_dl_close(struct util_dl_library *lib)
{
   BAD_IF(lib != LIB);
   e17_n.dl_close++;
}
