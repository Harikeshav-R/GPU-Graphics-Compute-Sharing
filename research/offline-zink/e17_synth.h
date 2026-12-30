/* E17 test-only contract between the synthetic DRM side (e17_drm.c), the fake
 * Vulkan side (e17_vk.c) and the test program (e17_test.c). Everything here is
 * invented data: no device or driver is ever touched.
 *
 * e17_drm.c defines e17_scn (with the matching defaults) and e17_n. The test
 * program changes e17_scn before its first EGL call and reads e17_n afterwards.
 * e17_vk.c defines only the three e17_dl_* functions.
 */
#ifndef E17_SYNTH_H
#define E17_SYNTH_H

#include <stdbool.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

/* Mesa builds with hidden visibility; these must be exported. */
#pragma GCC visibility push(default)

/* Stand-ins for util_dl_open and friends (util/u_dl.h). */
struct util_dl_library;
typedef void (*util_dl_proc)(void);
struct util_dl_library *e17_dl_open(const char *name); /* "libvulkan.so.1" only */
util_dl_proc e17_dl_get_proc(struct util_dl_library *lib, const char *sym);
void e17_dl_close(struct util_dl_library *lib);

struct e17_scenario {
   /* synthetic DRM: the node behind the render fd is 226:render_minor */
   uint32_t render_minor;
   /* what stat() of the render path says; differs only to tell the two apart */
   uint32_t path_minor;
   bool no_drm_devices; /* drmGetDevices2 finds nothing */
   bool fail_open;      /* opening a synthetic node fails */

   /* fake Vulkan */
   VkResult create_instance; /* result of vkCreateInstance */
   uint32_t pdev_count;      /* physical devices reported */
   /* 0: unchanged. Else the count from the third vkEnumeratePhysicalDevices
    * call on, i.e. after Zink chose a device and before E16 checks again. */
   uint32_t pdev_count_late;
   bool pdev_swap_late; /* from that call on, a different sole handle */
   uint8_t uuid[VK_UUID_SIZE];
   uint32_t vendor_id;
   VkPhysicalDeviceType device_type;
   VkDriverId driver_id;
   const char *device_name;
   bool drm_ext; /* advertise VK_EXT_physical_device_drm */
   bool drm_has_render;
   int64_t drm_render_major, drm_render_minor; /* as Vulkan reports them */
};

struct e17_counts {
   /* e17_drm.c */
   unsigned enum_drm;    /* drmGetDevices2 */
   unsigned get_device;  /* drmGetDevice2 */
   unsigned open_render; /* opens of the render node, failed ones included */
   unsigned open_card;   /* opens of the primary node: only software would */
   /* e17_vk.c */
   unsigned dl_open, dl_close;
   unsigned create_instance, destroy_instance;
   unsigned enum_pdev;     /* every vkEnumeratePhysicalDevices call */
   unsigned gate_props;    /* Properties2 with E16's chain: ID, Driver, DRM */
   unsigned gate_ext;      /* device-extension queries once enum_pdev >= 4 */
   unsigned create_device; /* vkCreateDevice calls; none ever succeeds */
   unsigned create_pdev_ok; /* of those, on the sole expected handle */
   unsigned device_group;   /* of those, with a device-group pNext */
   unsigned bad_args;       /* any call the fake did not expect */
};

extern struct e17_scenario e17_scn;
extern struct e17_counts e17_n;

#pragma GCC visibility pop

#endif /* E17_SYNTH_H */
