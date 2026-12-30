/* E17: one case per process (E16 allows one screen attempt per loaded driver),
 * through glvnd into the private patched EGL and Zink, against synthetic DRM
 * and Vulkan. No case may initialize successfully.
 *
 * Usage: e17_test --list | e17_test CASE /abs/install-prefix
 */
#include "e17_maps.h"

#include <dirent.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include "e17_synth.h"

#define UUID_ENV "ZINK_E16_EXPECT_UUID"
#define RDEV_ENV "ZINK_E16_EXPECT_RDEV"
#define OVERRIDE_ENV "MESA_LOADER_DRIVER_OVERRIDE"

/* How far an arm got. Totals since the start of the process. */
struct depth {
   unsigned open_render, dl_open, create_instance, destroy_instance;
   unsigned enum_pdev, gate_props, create_device;
   /* E16's own extension query: count and fill. */
   unsigned gate_ext;
};

/* EGL refused: nothing opened. */
#define AT_EGL {0, 0, 0, 0, 0, 0, 0}
/* The node was opened; Zink never loaded Vulkan. */
#define AT_NODE {1, 0, 0, 0, 0, 0, 0}
/* E16 refused on the expectations, before asking Vulkan anything. */
#define AT_EXPECT {1, 1, 1, 1, 2, 0, 0}
/* E16 refused a device that does not advertise the DRM extension. */
#define AT_NO_EXT {1, 1, 1, 1, 4, 0, 0, 2}
/* E16 refused on the identity Vulkan reported. */
#define AT_IDENTITY {1, 1, 1, 1, 4, 1, 0, 2}
/* Exactly one vkCreateDevice, which the fake fails. */
#define AT_CREATE {1, 1, 1, 1, 4, 1, 1, 2}
/* Zink chose no sole device after n enumeration calls. */
#define AT_ENUM(n) {1, 1, 1, 1, n, 0, 0}

enum route { DEVICE, DEFAULT_DISPLAY, SURFACELESS, NO_DEVICE };

struct test_case {
   const char *name;
   enum route route;
   void (*setup)(void);
   struct depth first;
   /* If set, run it and initialize the same display again. */
   void (*between)(void);
   struct depth total;
};

static void set(const char *name, const char *value)
{
   if (value ? setenv(name, value, 1) : unsetenv(name))
      exit(2);
}

static void nothing(void) {}
static void uuid_unset(void) { set(UUID_ENV, NULL); }
static void uuid_short(void) { set(UUID_ENV, "e1705eed0123456789abcdef0f1e2d3"); }
static void uuid_upper(void) { set(UUID_ENV, "E1705EED0123456789ABCDEF0F1E2D3C"); }
static void uuid_zero(void) { set(UUID_ENV, "00000000000000000000000000000000"); }
static void rdev_unset(void) { set(RDEV_ENV, NULL); }
static void rdev_padded(void) { set(RDEV_ENV, "226:0128"); }
static void rdev_primary(void) { set(RDEV_ENV, "226:0"); }
static void rdev_other(void) { set(RDEV_ENV, "226:129"); }
/* Only the fd is off: path, expectation and Vulkan all say 128, so E16 must
 * have taken the number from fstat of the fd. */
static void fd_other(void) { e17_scn.render_minor = 129; }
static void libgl_sw(void) { set("LIBGL_ALWAYS_SOFTWARE", "1"); }
static void libgl_sw_empty(void) { set("LIBGL_ALWAYS_SOFTWARE", ""); }
static void d3d_sw(void) { set("D3D_ALWAYS_SOFTWARE", "1"); }
static void d3d_sw_clear(void) { set("D3D_ALWAYS_SOFTWARE", NULL); }
static void no_override(void) { set(OVERRIDE_ENV, NULL); }
static void no_devices(void) { e17_scn.no_drm_devices = true; }
static void open_fails(void) { e17_scn.fail_open = true; }
static void open_works(void) { e17_scn.fail_open = false; }
static void instance_fails(void) { e17_scn.create_instance = VK_ERROR_INCOMPATIBLE_DRIVER; }
static void pdev_zero(void) { e17_scn.pdev_count = 0; }
static void pdev_plural(void) { e17_scn.pdev_count = 2; }
static void pdev_plural_late(void) { e17_scn.pdev_count_late = 2; }
static void pdev_swap_late(void) { e17_scn.pdev_swap_late = true; }
static void cpu_device(void) { e17_scn.device_type = VK_PHYSICAL_DEVICE_TYPE_CPU; }
static void integrated(void) { e17_scn.device_type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU; }
static void wrong_uuid(void) { e17_scn.uuid[0] ^= 1; }
static void wrong_vendor(void) { e17_scn.vendor_id = 0x1002; }
static void wrong_driver(void) { e17_scn.driver_id = VK_DRIVER_ID_MESA_NVK; }
static void wrong_name(void) { e17_scn.device_name = "E17 synthetic V100"; }
static void no_drm_ext(void) { e17_scn.drm_ext = false; }
static void no_render(void) { e17_scn.drm_has_render = false; }
static void wrong_major(void) { e17_scn.drm_render_major = 227; }
static void wrong_minor(void) { e17_scn.drm_render_minor = 129; }

static const struct test_case cases[] = {
   {"match", DEVICE, nothing, AT_CREATE},
   {"repeat-after-create", DEVICE, nothing, AT_CREATE,
    nothing, {2, 1, 1, 1, 4, 1, 1, 2}},
   {"repeat-after-refusal", DEVICE, uuid_unset, AT_EXPECT,
    nothing, {2, 1, 1, 1, 2, 0, 0}},
   {"repeat-after-instance-fail", DEVICE, instance_fails, {1, 1, 1, 0, 0, 0, 0},
    nothing, {2, 1, 1, 0, 0, 0, 0}},
   {"latch-spent-by-software-refusal", DEVICE, d3d_sw, AT_NODE,
    d3d_sw_clear, {2, 0, 0, 0, 0, 0, 0}},
   {"latch-unspent-by-open-failure", DEVICE, open_fails, AT_NODE,
    open_works, {2, 1, 1, 1, 4, 1, 1, 2}},
   {"default-display", DEFAULT_DISPLAY, nothing, AT_EGL},
   {"surfaceless", SURFACELESS, nothing, AT_EGL},
   {"libgl-software", DEVICE, libgl_sw, AT_EGL},
   {"libgl-software-empty", DEVICE, libgl_sw_empty, AT_NODE},
   {"d3d-software", DEVICE, d3d_sw, AT_NODE},
   {"no-driver-override", DEVICE, no_override, AT_NODE},
   {"no-drm-device", NO_DEVICE, no_devices, AT_EGL},
   {"open-fails", DEVICE, open_fails, AT_NODE},
   {"instance-fails", DEVICE, instance_fails, {1, 1, 1, 0, 0, 0, 0}},
   {"uuid-unset", DEVICE, uuid_unset, AT_EXPECT},
   {"uuid-short", DEVICE, uuid_short, AT_EXPECT},
   {"uuid-uppercase", DEVICE, uuid_upper, AT_EXPECT},
   {"uuid-zero", DEVICE, uuid_zero, AT_EXPECT},
   {"rdev-unset", DEVICE, rdev_unset, AT_EXPECT},
   {"rdev-leading-zero", DEVICE, rdev_padded, AT_EXPECT},
   {"rdev-primary-node", DEVICE, rdev_primary, AT_EXPECT},
   {"rdev-not-the-fd", DEVICE, rdev_other, AT_EXPECT},
   {"fd-not-the-rdev", DEVICE, fd_other, AT_EXPECT},
   {"pdev-zero", DEVICE, pdev_zero, AT_ENUM(1)},
   {"pdev-plural", DEVICE, pdev_plural, AT_ENUM(1)},
   {"pdev-plural-late", DEVICE, pdev_plural_late, AT_ENUM(3)},
   {"pdev-swapped-late", DEVICE, pdev_swap_late, AT_ENUM(4)},
   {"pdev-cpu", DEVICE, cpu_device, AT_ENUM(2)},
   {"no-drm-extension", DEVICE, no_drm_ext, AT_NO_EXT},
   {"wrong-uuid", DEVICE, wrong_uuid, AT_IDENTITY},
   {"wrong-vendor", DEVICE, wrong_vendor, AT_IDENTITY},
   {"wrong-driver", DEVICE, wrong_driver, AT_IDENTITY},
   {"wrong-name", DEVICE, wrong_name, AT_IDENTITY},
   {"integrated-gpu", DEVICE, integrated, AT_IDENTITY},
   {"vk-no-render-node", DEVICE, no_render, AT_IDENTITY},
   {"vk-wrong-major", DEVICE, wrong_major, AT_IDENTITY},
   {"vk-wrong-minor", DEVICE, wrong_minor, AT_IDENTITY},
};

#define NUM_CASES (sizeof(cases) / sizeof(cases[0]))

static unsigned open_fds(void)
{
   unsigned n = 0;
   DIR *dir = opendir("/proc/self/fd");
   if (!dir)
      exit(2);
   while (readdir(dir))
      n++;
   closedir(dir);
   return n;
}

static bool check(const char *what, unsigned got, unsigned want)
{
   if (got != want)
      fprintf(stderr, "e17: %s is %u, expected %u\n", what, got, want);
   return got == want;
}

static bool check_depth(const struct depth *want)
{
   bool ok = true;
   ok &= check("open_render", e17_n.open_render, want->open_render);
   ok &= check("open_card", e17_n.open_card, 0);
   ok &= check("dl_open", e17_n.dl_open, want->dl_open);
   ok &= check("dl_close", e17_n.dl_close, want->dl_open);
   ok &= check("create_instance", e17_n.create_instance, want->create_instance);
   ok &= check("destroy_instance", e17_n.destroy_instance, want->destroy_instance);
   ok &= check("enum_pdev", e17_n.enum_pdev, want->enum_pdev);
   ok &= check("gate_props", e17_n.gate_props, want->gate_props);
   ok &= check("gate_ext", e17_n.gate_ext, want->gate_ext);
   ok &= check("create_device", e17_n.create_device, want->create_device);
   ok &= check("create_pdev_ok", e17_n.create_pdev_ok, want->create_device);
   ok &= check("device_group", e17_n.device_group, 0);
   ok &= check("bad_args", e17_n.bad_args, 0);
   return ok;
}

static bool refused(EGLDisplay dpy)
{
   EGLint major, minor;
   const EGLBoolean ok = eglInitialize(dpy, &major, &minor);
   const EGLint error = eglGetError();
   return check("eglInitialize", ok, EGL_FALSE) &
          check("eglGetError", (unsigned)error, EGL_NOT_INITIALIZED);
}

static bool run(const struct test_case *c, const char *prefix)
{
   char path[PATH_MAX], uuid[2 * VK_UUID_SIZE + 1];
   for (unsigned i = 0; i < VK_UUID_SIZE; i++)
      snprintf(uuid + 2 * i, 3, "%02x", e17_scn.uuid[i]);
   snprintf(path, sizeof(path), "%s/share/glvnd/egl_vendor.d/50_mesa.json", prefix);
   set("__EGL_VENDOR_LIBRARY_FILENAMES", path);
   set(OVERRIDE_ENV, "zink");
   set(UUID_ENV, uuid);
   set(RDEV_ENV, "226:128");
   c->setup();

   /* Loads the vendor without creating or initializing a display. */
   const char *client = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
   if (!client || !*client || !e17_maps(prefix, 1))
      return false;

   EGLDisplay dpy = EGL_NO_DISPLAY;
   if (c->route == DEFAULT_DISPLAY) {
      dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
   } else if (c->route == SURFACELESS) {
      dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                  EGL_DEFAULT_DISPLAY, NULL);
   } else {
      PFNEGLQUERYDEVICESEXTPROC query =
         (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
      EGLDeviceEXT devices[4];
      EGLint count = -1;
      if (!query || !query(4, devices, &count))
         return false;
      if (c->route == NO_DEVICE) {
         bool ok = check("devices", (unsigned)count, 0);
         ok &= check("drm_enumerated", e17_n.enum_drm > 0, true);
         ok &= check_depth(&c->first);
         return ok;
      }
      if (!check("devices", (unsigned)count, 1))
         return false;
      dpy = eglGetPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devices[0], NULL);
   }
   if (dpy == EGL_NO_DISPLAY)
      return false;

   const unsigned fds = open_fds();
   /* Separate statements: the counters are read only after eglInitialize. */
   bool ok = refused(dpy);
   ok &= check_depth(&c->first);
   if (c->between) {
      c->between();
      ok &= refused(dpy);
      ok &= check_depth(&c->total);
   }
   /* Recorded, not asserted: upstream kopper keeps its probe fd on failure. */
   printf("{\"case\":\"%s\",\"fd_delta\":%d}\n", c->name, (int)(open_fds() - fds));
   return ok & e17_maps(prefix, 1);
}

int main(int argc, char **argv)
{
   if (argc == 2 && !strcmp(argv[1], "--list")) {
      for (unsigned i = 0; i < NUM_CASES; i++)
         puts(cases[i].name);
      return 0;
   }
   if (argc != 3)
      return 2;
   for (unsigned i = 0; i < NUM_CASES; i++) {
      if (strcmp(argv[1], cases[i].name))
         continue;
      const bool ok = run(&cases[i], argv[2]);
      printf("{\"case\":\"%s\",\"pass\":%s,\"open_render\":%u,\"open_card\":%u,"
             "\"dl_open\":%u,\"create_instance\":%u,\"destroy_instance\":%u,"
             "\"enum_pdev\":%u,\"gate_props\":%u,\"gate_ext\":%u,"
             "\"create_device\":%u,\"bad_args\":%u}\n",
             cases[i].name, ok ? "true" : "false", e17_n.open_render,
             e17_n.open_card, e17_n.dl_open, e17_n.create_instance,
             e17_n.destroy_instance,
             e17_n.enum_pdev, e17_n.gate_props, e17_n.gate_ext,
             e17_n.create_device, e17_n.bad_args);
      return ok ? 0 : 1;
   }
   return 2;
}
