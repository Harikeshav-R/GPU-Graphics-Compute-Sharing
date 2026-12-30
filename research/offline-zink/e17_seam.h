/* E17 test-only call renaming, per translation unit of the test copy of Mesa.
 *
 * wrap.sh replaces X.c by a wrapper that defines one E17_TU_* macro, includes
 * this header and then includes the unchanged source as X_prod.c. The system
 * headers come first, so only calls are renamed, never declarations. Without a
 * macro this is just the prototypes, for e17_drm.c.
 */
#ifndef E17_SEAM_H
#define E17_SEAM_H

#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <xf86drm.h>

#pragma GCC visibility push(default)
int e17_drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices);
int e17_drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device);
void e17_drmFreeDevice(drmDevicePtr *device);
drmVersionPtr e17_drmGetVersion(int fd);
void e17_drmFreeVersion(drmVersionPtr version);
int e17_open(const char *path, int flags);
int e17_stat(const char *path, struct stat *st);
int e17_fstat(int fd, struct stat *st);
char *e17_os_read_file(const char *filename, size_t *size);
/* A call the synthetic device cannot reach: aborts. */
void *e17_trap(const char *name) __attribute__((noreturn));
#pragma GCC visibility pop

#if defined(E17_TU_EGLDEVICE)
#define drmGetDevices2(f, d, n) e17_drmGetDevices2(f, d, n)
#define drmGetDevice2(fd, f, d) e17_drmGetDevice2(fd, f, d)
#define drmFreeDevice(d) e17_drmFreeDevice(d)
#elif defined(E17_TU_PLATFORM_DEVICE)
/* Only the master-fd route names nodes, and E17 has no such case. */
#define drmGetRenderDeviceNameFromFd(fd) \
   ((char *)e17_trap("drmGetRenderDeviceNameFromFd"))
#define drmGetPrimaryDeviceNameFromFd(fd) \
   ((char *)e17_trap("drmGetPrimaryDeviceNameFromFd"))
#elif defined(E17_TU_LOADER)
#include "util/os_file.h"
#define open(path, flags) e17_open(path, flags)
#define fstat(fd, st) e17_fstat(fd, st)
#define os_read_file(path, size) e17_os_read_file(path, size)
#define drmGetDevice2(fd, f, d) e17_drmGetDevice2(fd, f, d)
#define drmFreeDevice(d) e17_drmFreeDevice(d)
#define drmGetVersion(fd) e17_drmGetVersion(fd)
#define drmFreeVersion(v) e17_drmFreeVersion(v)
#define drmGetDevices2(f, d, n) ((int)(intptr_t)e17_trap("drmGetDevices2"))
#define drmFreeDevices(d, n) ((void)e17_trap("drmFreeDevices"))
#define drmGetDeviceFromDevId(id, f, d) \
   ((int)(intptr_t)e17_trap("drmGetDeviceFromDevId"))
#define drmGetDeviceNameFromFd2(fd) \
   ((char *)e17_trap("drmGetDeviceNameFromFd2"))
#elif defined(E17_TU_ZINK)
#include "util/u_dl.h"
#include "e17_synth.h"
#define drmGetDevice2(fd, f, d) e17_drmGetDevice2(fd, f, d)
#define drmFreeDevice(d) e17_drmFreeDevice(d)
#define stat(path, st) e17_stat(path, st)
#define fstat(fd, st) e17_fstat(fd, st)
#define util_dl_open(name) e17_dl_open(name)
#define util_dl_get_proc_address(lib, sym) e17_dl_get_proc(lib, sym)
#define util_dl_close(lib) e17_dl_close(lib)
#endif

#endif /* E17_SEAM_H */
