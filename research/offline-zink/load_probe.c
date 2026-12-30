/* E17 load probe: unmodified E16 libraries, one arm per process. Every arm that
 * creates a display expects eglInitialize to refuse.
 *
 * Usage: load_probe INSTALL_PREFIX ARM
 */
#include "e17_maps.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>

#define CHECK(cond)                                                      \
   do {                                                                  \
      if (!(cond)) {                                                     \
         fprintf(stderr, "load_probe: line %d: %s (egl 0x%04x)\n",       \
                 __LINE__, #cond, (unsigned)eglGetError());              \
         exit(1);                                                        \
      }                                                                  \
   } while (0)

/* Whether any mapped path contains needle. */
static int mapped(const char *needle)
{
   char line[PATH_MAX + 128];
   int found = 0;
   FILE *maps = fopen("/proc/self/maps", "r");
   if (!maps) {
      perror("load_probe: maps");
      exit(1);
   }
   while (fgets(line, sizeof(line), maps))
      found |= strstr(line, needle) != NULL;
   fclose(maps);
   return found;
}

static int private_mapped(void)
{
   return mapped("libEGL_mesa") || mapped("libgallium") || mapped("libglapi");
}

static void refused(const char *prefix, EGLDisplay dpy, int times)
{
   CHECK(dpy != EGL_NO_DISPLAY);
   for (int i = 0; i < times; i++) {
      CHECK(eglInitialize(dpy, NULL, NULL) == EGL_FALSE);
      CHECK(eglGetError() == EGL_NOT_INITIALIZED);
      /* Snapshot only: no Vulkan loader is mapped now. A transient
       * dlopen/dlclose, or what was attempted, would not show here.
       */
      CHECK(e17_maps(prefix, 0));
   }
}

static void no_display(EGLenum platform, void *native)
{
   CHECK(eglGetPlatformDisplay(platform, native, NULL) == EGL_NO_DISPLAY);
   CHECK(eglGetError() == EGL_BAD_PARAMETER);
}

int main(int argc, char **argv)
{
   CHECK(argc == 3);
   const char *prefix = argv[1], *arm = argv[2];

   CHECK(!private_mapped());
   const char *version = eglQueryString(EGL_NO_DISPLAY, EGL_VERSION);
   CHECK(version && !strcmp(version, "1.5 libglvnd"));
   /* loads the vendor libraries; creates no display */
   const char *extensions = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
   CHECK(extensions);

   if (!strcmp(arm, "no-vendor")) {
      CHECK(extensions[0] == '\0');
      CHECK(!private_mapped());
      CHECK(!e17_maps(prefix, 0));
      no_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY);
      CHECK(!private_mapped());
      return 0;
   }
   CHECK(extensions[0] != '\0');

   if (!strcmp(arm, "system-vendor")) {
      /* substitution must be visible, and refused before any display call */
      CHECK(mapped("/usr/lib/") && mapped("libEGL_mesa"));
      CHECK(!mapped(prefix));
      CHECK(!e17_maps(prefix, 0));
      return 0;
   }

   if (!e17_maps(prefix, 0))
      return 2; /* no display or initialize call */

   if (!strcmp(arm, "default")) {
      refused(prefix, eglGetDisplay(EGL_DEFAULT_DISPLAY), 2);
   } else if (!strcmp(arm, "surfaceless")) {
      refused(prefix, eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                            EGL_DEFAULT_DISPLAY, NULL), 2);
   } else if (!strcmp(arm, "devices")) {
      PFNEGLQUERYDEVICESEXTPROC query =
         (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
      EGLint count = -1;
      CHECK(query);
      CHECK(query(0, NULL, &count) == EGL_TRUE);
      CHECK(count == 0);
      /* the helper is not loaded, so the synthetic variant must not pass */
      CHECK(!e17_maps(prefix, 1));
      CHECK(e17_maps(prefix, 0));
   } else if (!strcmp(arm, "bad-device")) {
      int bogus = 0;
      no_display(EGL_PLATFORM_DEVICE_EXT, EGL_DEFAULT_DISPLAY);
      no_display(EGL_PLATFORM_DEVICE_EXT, &bogus);
      CHECK(e17_maps(prefix, 0));
   } else {
      fprintf(stderr, "load_probe: unknown arm %s\n", arm);
      return 1;
   }
   return 0;
}
