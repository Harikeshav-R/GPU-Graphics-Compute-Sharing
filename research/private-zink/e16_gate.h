/* E16 singleton device-creation gate for the private Zink build.
 *
 * e16_create() is the only route to vkCreateDevice. Any refusal returns
 * VK_ERROR_INITIALIZATION_FAILED without calling api->create; once it is
 * called, its result is returned unchanged. *out is VK_NULL_HANDLE unless the
 * result is VK_SUCCESS. No state is kept and nothing is logged.
 */
#ifndef E16_GATE_H
#define E16_GATE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

struct e16_dispatch {
   PFN_vkEnumeratePhysicalDevices enumerate;
   PFN_vkEnumerateDeviceExtensionProperties extensions;
   PFN_vkGetPhysicalDeviceProperties2 properties;
   PFN_vkCreateDevice create;
};

#define E16_DRM_MAJOR 226u
#define E16_DRM_RENDER_MINOR_MIN 128u
/* Far above any real chain or extension list; a cyclic chain exceeds it. */
#define E16_MAX_CHAIN 256u
#define E16_MAX_EXTENSIONS 4096u

static inline int e16_hex(char c)
{
   if (c >= '0' && c <= '9')
      return c - '0';
   if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
   return -1;
}

/* Exactly 32 lowercase hex digits, not all zero. Never reads past the NUL. */
static inline bool e16_parse_uuid(const char *s, uint8_t uuid[VK_UUID_SIZE])
{
   unsigned any = 0;
   if (!s)
      return false;
   for (size_t i = 0; i < VK_UUID_SIZE; i++) {
      const int hi = e16_hex(s[2 * i]);
      if (hi < 0)
         return false;
      const int lo = e16_hex(s[2 * i + 1]);
      if (lo < 0)
         return false;
      uuid[i] = (uint8_t)(hi << 4 | lo);
      any |= uuid[i];
   }
   return any && s[2 * VK_UUID_SIZE] == '\0';
}

/* Canonical decimal: no sign, space or leading zero; fits uint32_t. */
static inline bool e16_parse_u32(const char **s, uint32_t *value)
{
   const char *p = *s;
   uint32_t v = 0;
   if (*p < '0' || *p > '9' || (*p == '0' && p[1] >= '0' && p[1] <= '9'))
      return false;
   do {
      const uint32_t digit = (uint32_t)(*p - '0');
      if (v > (UINT32_MAX - digit) / 10)
         return false;
      v = v * 10 + digit;
      p++;
   } while (*p >= '0' && *p <= '9');
   *s = p;
   *value = v;
   return true;
}

/* "major:minor" naming a DRM render node. */
static inline bool e16_parse_rdev(const char *s, uint32_t *major, uint32_t *minor)
{
   return s && e16_parse_u32(&s, major) && *s++ == ':' &&
          e16_parse_u32(&s, minor) && *s == '\0' &&
          *major == E16_DRM_MAJOR && *minor >= E16_DRM_RENDER_MINOR_MIN;
}

/* Rejects any device group (even of one) and over-long or cyclic chains. */
static inline bool e16_chain_allowed(const void *pnext)
{
   const VkBaseInStructure *s = (const VkBaseInStructure *)pnext;
   for (unsigned n = 0; s; s = s->pNext, n++) {
      if (n == E16_MAX_CHAIN ||
          s->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO)
         return false;
   }
   return true;
}

/* The instance's only physical device, or VK_NULL_HANDLE on any other count,
 * query error or missing argument. */
static inline VkPhysicalDevice
e16_singleton(PFN_vkEnumeratePhysicalDevices enumerate, VkInstance instance)
{
   uint32_t count = 0;
   if (!enumerate || !instance ||
       enumerate(instance, &count, NULL) != VK_SUCCESS || count != 1)
      return VK_NULL_HANDLE;

   /* Room for two, so that a device appearing in between is seen. */
   VkPhysicalDevice devices[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   count = 2;
   if (enumerate(instance, &count, devices) != VK_SUCCESS || count != 1)
      return VK_NULL_HANDLE;
   return devices[0];
}

static inline bool e16_has_drm_extension(const struct e16_dispatch *api,
                                         VkPhysicalDevice selected)
{
   uint32_t count = 0;
   if (api->extensions(selected, NULL, &count, NULL) != VK_SUCCESS ||
       count == 0 || count > E16_MAX_EXTENSIONS)
      return false;

   VkExtensionProperties *list =
      (VkExtensionProperties *)calloc(count, sizeof(*list));
   if (!list)
      return false;

   const uint32_t expected = count;
   bool found = false;
   if (api->extensions(selected, NULL, &count, list) == VK_SUCCESS &&
       count == expected) {
      for (uint32_t i = 0; i < count && !found; i++)
         found = strncmp(list[i].extensionName,
                         VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME,
                         VK_MAX_EXTENSION_NAME_SIZE) == 0;
   }
   free(list);
   return found;
}

/* Queried into fresh zeroed structs: an unfilled field refuses. */
static inline bool e16_identity_allowed(const struct e16_dispatch *api,
                                        VkPhysicalDevice selected,
                                        const uint8_t uuid[VK_UUID_SIZE],
                                        uint32_t major, uint32_t minor)
{
   VkPhysicalDeviceDrmPropertiesEXT drm = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
   };
   VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      .pNext = &drm,
   };
   VkPhysicalDeviceIDProperties id = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
      .pNext = &driver,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &id,
   };
   api->properties(selected, &props);

   const VkPhysicalDeviceProperties *base = &props.properties;
   return base->vendorID == 0x10de &&
          base->deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
          base->apiVersion >= VK_API_VERSION_1_2 &&
          memchr(base->deviceName, '\0', sizeof(base->deviceName)) &&
          strstr(base->deviceName, "A100") &&
          driver.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY &&
          memcmp(id.deviceUUID, uuid, VK_UUID_SIZE) == 0 &&
          drm.hasRender == VK_TRUE && drm.renderMajor == (int64_t)major &&
          drm.renderMinor == (int64_t)minor;
}

/* uuid and rdev are the handoff expectations; fd_major and fd_minor come from
 * the character device fd that the caller has already checked with fstat. */
static inline VkResult e16_create(const struct e16_dispatch *api,
                                  VkInstance instance,
                                  VkPhysicalDevice selected,
                                  const VkDeviceCreateInfo *info, VkDevice *out,
                                  const char *uuid, const char *rdev,
                                  unsigned fd_major, unsigned fd_minor)
{
   if (!out)
      return VK_ERROR_INITIALIZATION_FAILED;
   *out = VK_NULL_HANDLE;

   uint8_t expected_uuid[VK_UUID_SIZE];
   uint32_t major, minor;
   if (!api || !api->enumerate || !api->extensions || !api->properties ||
       !api->create || !instance || !selected || !info ||
       !e16_parse_uuid(uuid, expected_uuid) ||
       !e16_parse_rdev(rdev, &major, &minor) || fd_major != major ||
       fd_minor != minor || !e16_chain_allowed(info->pNext) ||
       e16_singleton(api->enumerate, instance) != selected ||
       !e16_has_drm_extension(api, selected) ||
       !e16_identity_allowed(api, selected, expected_uuid, major, minor))
      return VK_ERROR_INITIALIZATION_FAILED;

   VkDevice device = VK_NULL_HANDLE;
   const VkResult result = api->create(selected, info, NULL, &device);
   if (result == VK_SUCCESS)
      *out = device;
   return result;
}

#endif /* E16_GATE_H */
