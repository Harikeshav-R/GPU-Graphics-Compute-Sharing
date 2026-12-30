/* CPU-only tests of e16_gate.h against a fabricated dispatch table. No loader.
 *   cc -std=c11 -Wall -Wextra -Werror -pedantic -I<mesa>/include test_gate.c
 * All identities are synthetic. */
#define _POSIX_C_SOURCE 200809L
#define VK_NO_PROTOTYPES /* a direct vk* call in the gate cannot compile */

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "e16_gate.h"

#define UUID_HEX "0123456789abcdeffedcba9876543210"
#define RDEV "226:128"
#define DRM_EXT VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME
#define LEN(a) (sizeof(a) / sizeof((a)[0]))

static const uint8_t uuid_bytes[VK_UUID_SIZE] = {
   0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
   0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
};

/* Dispatchable handles are opaque pointers; these only need distinct addresses. */
static char obj_instance, obj_pdev, obj_other, obj_device, obj_stale;
#define INSTANCE ((VkInstance)(void *)&obj_instance)
#define PDEV ((VkPhysicalDevice)(void *)&obj_pdev)
#define OTHER ((VkPhysicalDevice)(void *)&obj_other)
#define DEVICE ((VkDevice)(void *)&obj_device)
#define STALE ((VkDevice)(void *)&obj_stale)

/* One response of an enumeration call: the count query [0] or the fill [1]. */
struct reply {
   VkResult result;
   uint32_t count;
};

static struct fake {
   /* physical devices */
   struct reply dev[2];
   VkPhysicalDevice handle[3];
   /* extensions */
   struct reply ext[2];
   const char *drm_name;
   uint32_t drm_index;
   /* properties */
   VkPhysicalDeviceProperties props;
   uint8_t uuid[VK_UUID_SIZE];
   VkDriverId driver;
   VkBool32 has_render;
   int64_t render_major, render_minor;
   int skip_fill; /* sType the fake leaves unfilled */
   /* create */
   VkResult create_result;
   const VkDeviceCreateInfo *info;
   /* observations */
   unsigned creates, bad_args;
} f;

static VkDeviceCreateInfo info;
static const char *arg_uuid, *arg_rdev;
static unsigned arg_major, arg_minor;
static struct e16_dispatch api;
static VkPhysicalDevice arg_selected;
static unsigned attempts, failures;

static VKAPI_ATTR VkResult VKAPI_CALL
fake_enumerate(VkInstance instance, uint32_t *count, VkPhysicalDevice *devices)
{
   const struct reply *r = &f.dev[devices != NULL];
   f.bad_args += instance != INSTANCE;
   VkResult result = r->result;
   if (devices) {
      /* never write past the caller's capacity, whatever is reported */
      uint32_t n = *count < r->count ? *count : r->count;
      for (uint32_t i = 0; i < n && i < LEN(f.handle); i++)
         devices[i] = f.handle[i];
      if (result == VK_SUCCESS && *count < r->count) {
         *count = n;
         return VK_INCOMPLETE;
      }
   }
   *count = r->count;
   return result;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fake_extensions(VkPhysicalDevice pdev, const char *layer, uint32_t *count,
                VkExtensionProperties *out)
{
   const struct reply *r = &f.ext[out != NULL];
   f.bad_args += pdev != PDEV || layer != NULL;
   VkResult result = r->result;
   if (out) {
      uint32_t n = *count < r->count ? *count : r->count;
      for (uint32_t i = 0; i < n; i++) {
         memset(&out[i], 0, sizeof(out[i]));
         if (i == f.drm_index)
            snprintf(out[i].extensionName, sizeof(out[i].extensionName), "%s",
                     f.drm_name);
         else
            snprintf(out[i].extensionName, sizeof(out[i].extensionName),
                     "VK_FAKE_extension_%u", (unsigned)i);
      }
      if (result == VK_SUCCESS && *count < r->count) {
         *count = n;
         return VK_INCOMPLETE;
      }
      *count = n;
      return result;
   }
   *count = r->count;
   return result;
}

static VKAPI_ATTR void VKAPI_CALL
fake_properties(VkPhysicalDevice pdev, VkPhysicalDeviceProperties2 *p)
{
   f.bad_args += pdev != PDEV ||
                 p->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
   p->properties = f.props;
   for (VkBaseOutStructure *s = p->pNext; s; s = s->pNext) {
      if ((int)s->sType == f.skip_fill)
         continue;
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES) {
         VkPhysicalDeviceIDProperties *id = (void *)s;
         memcpy(id->deviceUUID, f.uuid, sizeof(f.uuid));
      } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES) {
         VkPhysicalDeviceDriverProperties *d = (void *)s;
         d->driverID = f.driver;
      } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT) {
         VkPhysicalDeviceDrmPropertiesEXT *d = (void *)s;
         d->hasRender = f.has_render;
         d->renderMajor = f.render_major;
         d->renderMinor = f.render_minor;
      }
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
fake_create(VkPhysicalDevice pdev, const VkDeviceCreateInfo *ci,
            const VkAllocationCallbacks *alloc, VkDevice *out)
{
   f.creates++;
   f.bad_args += pdev != PDEV || ci != f.info || alloc != NULL || !out;
   /* a failing driver may leave garbage behind */
   if (out)
      *out = f.create_result == VK_SUCCESS ? DEVICE : STALE;
   return f.create_result;
}

/* Restore the single passing configuration. */
static void
reset(void)
{
   memset(&f, 0, sizeof(f));
   f.dev[0] = f.dev[1] = (struct reply){VK_SUCCESS, 1};
   f.handle[0] = PDEV;
   f.handle[1] = f.handle[2] = OTHER;
   f.ext[0] = f.ext[1] = (struct reply){VK_SUCCESS, 3};
   f.drm_name = DRM_EXT;
   f.drm_index = 1;
   f.props.apiVersion = VK_API_VERSION_1_2;
   f.props.vendorID = 0x10de;
   f.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
   snprintf(f.props.deviceName, sizeof(f.props.deviceName), "%s",
            "NVIDIA A100-SXM4-40GB");
   memcpy(f.uuid, uuid_bytes, sizeof(f.uuid));
   f.driver = VK_DRIVER_ID_NVIDIA_PROPRIETARY;
   f.has_render = VK_TRUE;
   f.render_major = 226;
   f.render_minor = 128;
   f.create_result = VK_SUCCESS;
   f.info = &info;

   info = (VkDeviceCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
   arg_uuid = UUID_HEX;
   arg_rdev = RDEV;
   arg_major = 226;
   arg_minor = 128;
   arg_selected = PDEV;
   api = (struct e16_dispatch){
      .enumerate = fake_enumerate,
      .extensions = fake_extensions,
      .properties = fake_properties,
      .create = fake_create,
   };
}

/* Run one attempt and check result, create count and exposed handle. */
static void
expect(const char *name, unsigned item, VkResult want, unsigned creates)
{
   VkDevice out = STALE;
   VkDevice want_out = creates && want == VK_SUCCESS ? DEVICE : VK_NULL_HANDLE;
   attempts++;
   f.creates = 0;
   VkResult got = e16_create(&api, INSTANCE, arg_selected, &info, &out,
                             arg_uuid, arg_rdev, arg_major, arg_minor);
   if (got != want || f.creates != creates || out != want_out || f.bad_args) {
      fprintf(stderr,
              "FAIL %s[%u]: result %d (want %d), creates %u (want %u), "
              "handle %s, bad args %u\n",
              name, item, (int)got, (int)want, f.creates, creates,
              out == want_out ? "ok" : "wrong", f.bad_args);
      failures++;
   }
}

#define VETO(name, item) \
   expect((name), (unsigned)(item), VK_ERROR_INITIALIZATION_FAILED, 0)
#define PASS(name, item) expect((name), (unsigned)(item), VK_SUCCESS, 1)

static void
test_accept(void)
{
   reset();
   PASS("baseline", 0);
   /* no state carried between attempts: neither a cached pass nor a latch */
   PASS("repeat", 0);
   f.uuid[0] ^= 1;
   VETO("pass is not cached", 0);

   reset();
   f.props.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
   PASS("api 1.3", 0);

   reset();
   arg_rdev = "226:255";
   arg_minor = 255;
   f.render_minor = 255;
   PASS("render minor 255", 0);

   reset();
   f.ext[0].count = f.ext[1].count = 300;
   f.drm_index = 299;
   PASS("drm extension last of 300", 0);
}

static void
test_expectation_strings(void)
{
   static const char *const bad_uuid[] = {
      NULL,
      "",
      "0123456789abcdeffedcba987654321",   /* 31 */
      "0123456789abcdeffedcba98765432100", /* 33 */
      "0123456789ABCDEFFEDCBA9876543210",
      "0123456789abcdeffedcba987654321F",
      "01234567-89ab-cdef-fedc-ba9876543210",
      "GPU-0123456789abcdeffedcba9876543210",
      "MIG-0123456789abcdeffedcba9876543210",
      " " UUID_HEX,
      UUID_HEX " ",
      UUID_HEX "\n",
      "0x23456789abcdeffedcba9876543210",
      "0x" UUID_HEX,
      "+123456789abcdeffedcba9876543210",
      " 123456789abcdeffedcba9876543210",
      "0123456789abcdeffedcba987654321g",
      "g123456789abcdeffedcba9876543210",
      "00000000000000000000000000000000",
   };
   for (unsigned i = 0; i < LEN(bad_uuid); i++) {
      reset();
      arg_uuid = bad_uuid[i];
      VETO("uuid string", i);
   }

   /* an all-zero identity is refused even when the device reports it */
   reset();
   arg_uuid = "00000000000000000000000000000000";
   memset(f.uuid, 0, sizeof(f.uuid));
   VETO("all-zero identity match", 0);

   /* fd and DRM facts stay 226:128, so any lenient parse would be accepted */
   static const char *const bad_rdev[] = {
      NULL,
      "",
      "226",
      "226:",
      ":128",
      "226::128",
      "226:128:0",
      "226/128",
      "226,128",
      " 226:128",
      "226 :128",
      "226: 128",
      "226:128 ",
      "226:128\n",
      "226:128x",
      "+226:128",
      "226:+128",
      "-226:128",
      "226:-128",
      "0226:128",
      "226:0128",
      "0xe2:128",
      "226:0x80",
      "4294967522:128",           /* 226 mod 2^32 */
      "226:4294967424",           /* 128 mod 2^32 */
      "18446744073709551842:128", /* 226 mod 2^64 */
      "226:18446744073709551744", /* 128 mod 2^64 */
   };
   for (unsigned i = 0; i < LEN(bad_rdev); i++) {
      reset();
      arg_rdev = bad_rdev[i];
      VETO("rdev string", i);
   }
}

static void
test_rdev_binding(void)
{
   reset();
   arg_major = 225;
   VETO("fd major mismatch", 0);

   reset();
   arg_minor = 129;
   VETO("fd minor mismatch", 0);

   reset();
   arg_rdev = "226:129";
   VETO("expected minor differs from fd and device", 0);

   /* consistent everywhere, but not a DRM render node */
   static const struct {
      const char *rdev;
      unsigned major, minor;
   } not_render[] = {
      {"225:128", 225, 128},
      {"0:128", 0, 128},
      {"226:0", 226, 0},
      {"226:127", 226, 127},
   };
   for (unsigned i = 0; i < LEN(not_render); i++) {
      reset();
      arg_rdev = not_render[i].rdev;
      arg_major = not_render[i].major;
      arg_minor = not_render[i].minor;
      f.render_major = not_render[i].major;
      f.render_minor = not_render[i].minor;
      VETO("not a render node", i);
   }

   reset();
   f.has_render = VK_FALSE;
   VETO("hasRender false", 0);

   static const int64_t bad_major[] = {0, 225, -226, INT64_C(4294967522)};
   for (unsigned i = 0; i < LEN(bad_major); i++) {
      reset();
      f.render_major = bad_major[i];
      VETO("device renderMajor", i);
   }
   static const int64_t bad_minor[] = {0, 127, 129, -1, INT64_C(4294967424)};
   for (unsigned i = 0; i < LEN(bad_minor); i++) {
      reset();
      f.render_minor = bad_minor[i];
      VETO("device renderMinor", i);
   }

   reset();
   f.skip_fill = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
   VETO("drm properties unfilled", 0);
}

static void
test_physical_devices(void)
{
   static const uint32_t counts[] = {0, 2, 3, UINT32_MAX};
   for (unsigned i = 0; i < LEN(counts); i++) {
      reset();
      f.dev[0].count = f.dev[1].count = counts[i];
      VETO("device count", i);
   }
   /* count query and fill disagree */
   static const uint32_t changed[] = {0, 2};
   for (unsigned i = 0; i < LEN(changed); i++) {
      reset();
      f.dev[1].count = changed[i];
      VETO("device count changed on fill", i);
      reset();
      f.dev[0].count = changed[i];
      VETO("device count changed after query", i);
   }

   static const VkResult bad[] = {
      VK_INCOMPLETE,
      VK_NOT_READY,
      VK_ERROR_OUT_OF_HOST_MEMORY,
      VK_ERROR_INITIALIZATION_FAILED,
   };
   for (unsigned call = 0; call < 2; call++) {
      for (unsigned i = 0; i < LEN(bad); i++) {
         reset();
         f.dev[call].result = bad[i];
         VETO(call ? "device fill result" : "device count result", i);
      }
   }

   reset();
   f.handle[0] = OTHER;
   VETO("sole device is not the selected one", 0);

   reset();
   f.handle[0] = VK_NULL_HANDLE;
   VETO("fill returned no handle", 0);

   /* selected device present, but not alone: never filter down to it */
   reset();
   f.dev[0].count = f.dev[1].count = 2;
   f.handle[0] = OTHER;
   f.handle[1] = PDEV;
   VETO("selected device second of two", 0);
}

/* Initial selection, as the adapter takes it before the final gate. */
static void
expect_selection(const char *name, unsigned item, VkPhysicalDevice want)
{
   arg_selected = e16_singleton(api.enumerate, INSTANCE);
   if (arg_selected != want || f.bad_args) {
      fprintf(stderr, "FAIL %s[%u]: wrong selection or arguments\n", name, item);
      failures++;
   }
}

static void
test_selection(void)
{
   reset();
   expect_selection("initial selection", 0, PDEV);
   PASS("selection then create", 0);

   /* a refused selection stays refused when the list later looks right */
   static const struct {
      unsigned call;
      struct reply reply;
   } bad[] = {
      {0, {VK_SUCCESS, 0}},
      {0, {VK_SUCCESS, 2}},
      {0, {VK_SUCCESS, UINT32_MAX}},
      {0, {VK_INCOMPLETE, 1}},
      {0, {VK_ERROR_OUT_OF_HOST_MEMORY, 1}},
      {1, {VK_SUCCESS, 0}},
      {1, {VK_SUCCESS, 2}},
      {1, {VK_SUCCESS, 3}},
      {1, {VK_INCOMPLETE, 1}},
      {1, {VK_ERROR_INITIALIZATION_FAILED, 1}},
   };
   for (unsigned i = 0; i < LEN(bad); i++) {
      reset();
      f.dev[bad[i].call] = bad[i].reply;
      expect_selection("refused selection", i, VK_NULL_HANDLE);
      f.dev[0] = f.dev[1] = (struct reply){VK_SUCCESS, 1};
      VETO("create after refused selection", i);
   }

   reset();
   f.handle[0] = VK_NULL_HANDLE;
   expect_selection("missing handle", 0, VK_NULL_HANDLE);
   f.handle[0] = PDEV;
   VETO("create after missing handle", 0);

   reset();
   if (e16_singleton(NULL, INSTANCE) || e16_singleton(api.enumerate, NULL) ||
       f.bad_args) {
      fprintf(stderr, "FAIL selection with missing argument\n");
      failures++;
   }

   /* the list changes between selection and the final gate */
   static const struct {
      uint32_t count;
      int missing;
      VkResult result;
   } later[] = {
      {0, 0, VK_SUCCESS},
      {2, 0, VK_SUCCESS},
      {1, 1, VK_SUCCESS},
      {1, 0, VK_ERROR_OUT_OF_HOST_MEMORY},
   };
   for (unsigned i = 0; i < LEN(later); i++) {
      reset();
      expect_selection("selection before change", i, PDEV);
      f.dev[0] = f.dev[1] = (struct reply){later[i].result, later[i].count};
      if (later[i].missing)
         f.handle[0] = VK_NULL_HANDLE;
      VETO("list changed after selection", i);
   }

   /* sole device replaced, in either direction */
   reset();
   expect_selection("selection before replacement", 0, PDEV);
   f.handle[0] = OTHER;
   VETO("handle replaced after selection", 0);

   reset();
   f.handle[0] = OTHER;
   expect_selection("selection of replaced device", 0, OTHER);
   f.handle[0] = PDEV;
   VETO("initial and final handles differ", 0);
}

static void
test_extensions(void)
{
   static const VkResult bad[] = {
      VK_INCOMPLETE,
      VK_ERROR_OUT_OF_HOST_MEMORY,
      VK_ERROR_LAYER_NOT_PRESENT,
   };
   for (unsigned call = 0; call < 2; call++) {
      for (unsigned i = 0; i < LEN(bad); i++) {
         reset();
         f.ext[call].result = bad[i];
         VETO(call ? "extension fill result" : "extension count result", i);
      }
   }

   reset();
   f.ext[0].count = f.ext[1].count = 0;
   VETO("no extensions", 0);

   static const char *const near_miss[] = {
      "VK_EXT_physical_device_dr",
      "VK_EXT_physical_device_drm2",
      "VK_EXT_pci_bus_info",
   };
   for (unsigned i = 0; i < LEN(near_miss); i++) {
      reset();
      f.drm_name = near_miss[i];
      VETO("drm extension not advertised", i);
   }

   reset();
   f.ext[1].count = 1; /* the DRM entry at index 1 is no longer returned */
   VETO("extension list shrank", 0);

   reset();
   f.ext[1].count = 4;
   VETO("extension list grew", 0);
}

static void
test_identity(void)
{
   static const uint32_t vendors[] = {0, 0x1002, 0x8086, 0x10005};
   for (unsigned i = 0; i < LEN(vendors); i++) {
      reset();
      f.props.vendorID = vendors[i];
      VETO("vendor", i);
   }

   static const VkPhysicalDeviceType types[] = {
      VK_PHYSICAL_DEVICE_TYPE_OTHER,
      VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
      VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,
      VK_PHYSICAL_DEVICE_TYPE_CPU,
   };
   for (unsigned i = 0; i < LEN(types); i++) {
      reset();
      f.props.deviceType = types[i];
      VETO("device type", i);
   }

   static const uint32_t versions[] = {
      0,
      VK_API_VERSION_1_0,
      VK_API_VERSION_1_1,
      VK_MAKE_API_VERSION(0, 1, 1, 999),
   };
   for (unsigned i = 0; i < LEN(versions); i++) {
      reset();
      f.props.apiVersion = versions[i];
      VETO("api version", i);
   }

   static const char *const names[] = {
      "",
      "NVIDIA A10",
      "NVIDIA H100",
      "NVIDIA A10G 0",
      "Tesla V100-SXM2-16GB",
   };
   for (unsigned i = 0; i < LEN(names); i++) {
      reset();
      memset(f.props.deviceName, 0, sizeof(f.props.deviceName));
      snprintf(f.props.deviceName, sizeof(f.props.deviceName), "%s", names[i]);
      VETO("device name", i);
   }

   reset();
   memset(f.props.deviceName, 'x', sizeof(f.props.deviceName));
   VETO("unterminated device name", 0);

   static const VkDriverId drivers[] = {
      (VkDriverId)0,
      VK_DRIVER_ID_MESA_NVK,
      VK_DRIVER_ID_MESA_LLVMPIPE,
      VK_DRIVER_ID_AMD_PROPRIETARY,
   };
   for (unsigned i = 0; i < LEN(drivers); i++) {
      reset();
      f.driver = drivers[i];
      VETO("driver id", i);
   }

   for (unsigned i = 0; i < VK_UUID_SIZE; i++) {
      reset();
      f.uuid[i] ^= 0x01;
      VETO("uuid byte", i);
   }

   static const VkStructureType unfilled[] = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   for (unsigned i = 0; i < LEN(unfilled); i++) {
      reset();
      f.skip_fill = (int)unfilled[i];
      VETO("identity struct unfilled", i);
   }
}

static void
test_create_info_chain(void)
{
   VkPhysicalDevice members[] = {PDEV};
   VkDeviceGroupDeviceCreateInfo group = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO,
      .pPhysicalDevices = members,
   };
   VkPhysicalDeviceFeatures2 feats[16];

   for (uint32_t n = 0; n <= 1; n++) {
      reset();
      group.pNext = NULL;
      group.physicalDeviceCount = n;
      info.pNext = &group;
      VETO("device group at head", n);
   }

   for (unsigned i = 0; i < LEN(feats); i++)
      feats[i] = (VkPhysicalDeviceFeatures2){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = i + 1 < LEN(feats) ? &feats[i + 1] : NULL,
      };

   reset();
   info.pNext = &feats[0];
   PASS("long chain without group", 0);

   feats[LEN(feats) - 1].pNext = &group;
   group.pNext = NULL;
   VETO("device group at tail", 0);

   reset();
   info.pNext = &feats[0];
   feats[0].pNext = &feats[0];
   VETO("self cycle", 0);

   feats[0].pNext = &feats[1];
   feats[1].pNext = &feats[0];
   VETO("two-node cycle", 0);

   feats[1].pNext = &feats[2];
   feats[2].pNext = &feats[3];
   feats[3].pNext = &feats[2];
   VETO("cycle behind a tail", 0);
}

static void
test_dispatch(void)
{
   reset();
   api.enumerate = NULL;
   VETO("missing enumerate", 0);
   reset();
   api.extensions = NULL;
   VETO("missing extensions", 0);
   reset();
   api.properties = NULL;
   VETO("missing properties", 0);
   reset();
   api.create = NULL;
   VETO("missing create", 0);
}

static void
test_create_failure(void)
{
   /* propagated unchanged, one attempt, no handle exposed */
   static const VkResult errors[] = {
      VK_ERROR_OUT_OF_HOST_MEMORY,
      VK_ERROR_OUT_OF_DEVICE_MEMORY,
      VK_ERROR_INITIALIZATION_FAILED,
      VK_ERROR_DEVICE_LOST,
      VK_ERROR_EXTENSION_NOT_PRESENT,
      VK_ERROR_FEATURE_NOT_PRESENT,
      VK_ERROR_TOO_MANY_OBJECTS,
      VK_NOT_READY,
      VK_INCOMPLETE,
   };
   for (unsigned i = 0; i < LEN(errors); i++) {
      reset();
      f.create_result = errors[i];
      expect("create error", i, errors[i], 1);
   }
}

int
main(void)
{
   alarm(10); /* a pNext cycle must terminate, not hang the run */
   test_accept();
   test_expectation_strings();
   test_rdev_binding();
   test_physical_devices();
   test_selection();
   test_extensions();
   test_identity();
   test_create_info_chain();
   test_dispatch();
   test_create_failure();
   if (failures) {
      fprintf(stderr, "%u of %u attempts failed\n", failures, attempts);
      return 1;
   }
   printf("e16 gate tests: %u attempts, 0 failures\n", attempts);
   return 0;
}
