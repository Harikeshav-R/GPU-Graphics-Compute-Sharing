/* E17 pre-initialization provenance check over /proc/self/maps.
 * Include before any other header (it needs _GNU_SOURCE).
 */
#ifndef E17_MAPS_H
#define E17_MAPS_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>

static int e17_starts(const char *s, const char *prefix)
{
   return !strncmp(s, prefix, strlen(prefix));
}

#if defined(__aarch64__)
#define E17_SYSLIB "/usr/lib/aarch64-linux-gnu/"
#elif defined(__x86_64__)
#define E17_SYSLIB "/usr/lib/x86_64-linux-gnu/"
#else
#error "no system library directory for this architecture"
#endif

/* 1 only if the private vendor, gallium and glapi under prefix/lib and the
 * system libEGL.so.1 and libGLdispatch.so.0 are the mapped files (path, device
 * and inode), the synthetic helper is mapped from prefix/lib iff synthetic, and
 * no competing EGL, GL, Gallium or Vulkan library is mapped. Otherwise 0, with
 * the reason on stderr. A snapshot of one process: not file contents (hash them
 * separately) and not anything already unloaded.
 */
static int e17_maps(const char *prefix, int synthetic)
{
   /* relative names are under prefix/lib; the optional helper is last */
   static const char *const names[] = {
      "libEGL_mesa.so.0.0.0", "libgallium-24.2.8.so", "libglapi.so.0.0.0",
      E17_SYSLIB "libEGL.so.1", E17_SYSLIB "libGLdispatch.so.0",
      "libe17synth.so",
   };
   static const char *const competing[] = {
      "libEGL_", "libgallium", "libglapi", "libe17synth", "libvulkan", "libGL.so",
      "libGLX", "libGLES", "libOpenGL", "libgbm", "libLLVM", "libEGL.so",
      "libGLdispatch",
   };
   struct stat want[6];
   char expected[6][PATH_MAX];
   int seen[6] = {0}, ok = 1;
   const int count = synthetic ? 6 : 5;

   for (int i = 0; i < count; i++) {
      char path[PATH_MAX];
      const int system = names[i][0] == '/';
      if ((size_t)snprintf(path, sizeof(path), "%s%s%s", system ? "" : prefix,
                           system ? "" : "/lib/", names[i]) >= sizeof(path) ||
          !realpath(path, expected[i]) || stat(expected[i], &want[i])) {
         fprintf(stderr, "e17_maps: missing expected %s\n", names[i]);
         return 0;
      }
   }

   FILE *maps = fopen("/proc/self/maps", "r");
   if (!maps) {
      fprintf(stderr, "e17_maps: cannot read maps\n");
      return 0;
   }

   char line[PATH_MAX + 128];
   while (fgets(line, sizeof(line), maps)) {
      unsigned int dev_major, dev_minor;
      unsigned long inode;
      int at = 0;
      if (!strchr(line, '\n')) {
         fprintf(stderr, "e17_maps: truncated maps line\n");
         ok = 0;
         break;
      }
      line[strcspn(line, "\n")] = '\0';
      if (sscanf(line, "%*s %*s %*s %x:%x %lu %n", &dev_major, &dev_minor, &inode, &at) != 3) {
         fprintf(stderr, "e17_maps: unparsed maps line\n");
         ok = 0;
         break;
      }
      const char *path = line + at;
      if (path[0] != '/')
         continue;
      const char *base = strrchr(path, '/') + 1;

      int match = -1;
      for (int i = 0; i < count; i++)
         if (!strcmp(path, expected[i]) && inode == want[i].st_ino &&
             dev_major == major(want[i].st_dev) && dev_minor == minor(want[i].st_dev))
            match = i;
      if (match >= 0) {
         seen[match] = 1;
         continue;
      }

      int bad = strstr(base, "_dri.so") != NULL;
      for (size_t i = 0; i < sizeof(competing) / sizeof(competing[0]); i++)
         bad |= e17_starts(base, competing[i]);
      if (bad) {
         fprintf(stderr, "e17_maps: unexpected mapping %s\n", path);
         ok = 0;
      }
   }
   if (ferror(maps))
      ok = 0;
   fclose(maps);

   for (int i = 0; i < count; i++)
      if (!seen[i]) {
         fprintf(stderr, "e17_maps: expected %s is not mapped\n", names[i]);
         ok = 0;
      }
   return ok;
}

#endif
