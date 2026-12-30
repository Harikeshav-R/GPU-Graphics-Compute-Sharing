/* E17 test-only synthetic DRM: one invented NVIDIA PCI device whose nodes do
 * not exist. An "open node" is an anonymous memfd, so dup and close stay real
 * while fstat reports a DRM character device. */
#include "e17_seam.h"
#include "e17_synth.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define PREFIX "/e17-synthetic/"
#define CARD PREFIX "card0"
#define RENDER PREFIX "renderD"
#define DRM_MAJOR 226
#define MAX_NODES 16

struct e17_scenario e17_scn = {
   .render_minor = 128,
   .path_minor = 128,
   .create_instance = VK_SUCCESS,
   .pdev_count = 1,
   .uuid = {0xe1, 0x70, 0x5e, 0xed, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd,
            0xef, 0x0f, 0x1e, 0x2d, 0x3c},
   .vendor_id = 0x10de,
   .device_type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
   .driver_id = VK_DRIVER_ID_NVIDIA_PROPRIETARY,
   .device_name = "E17 synthetic A100",
   .drm_ext = true,
   .drm_has_render = true,
   .drm_render_major = DRM_MAJOR,
   .drm_render_minor = 128,
};
struct e17_counts e17_n;

static struct {
   dev_t dev;
   ino_t ino;
   unsigned minor;
} nodes[MAX_NODES];
static unsigned num_nodes;

void *
e17_trap(const char *name)
{
   fprintf(stderr, "e17: unexpected call: %s\n", name);
   abort();
}

/* Is path a synthetic node, and which minor? */
static bool
node_minor(const char *path, unsigned *minor)
{
   if (!strcmp(path, CARD))
      *minor = 0;
   else if (!strcmp(path, RENDER))
      *minor = e17_scn.render_minor;
   else
      return false;
   return true;
}

static void
as_drm_node(struct stat *st, unsigned minor)
{
   st->st_mode = S_IFCHR | 0660;
   st->st_rdev = makedev(DRM_MAJOR, minor);
}

/* The loader opens nothing but device nodes, so any other path is a leak. */
int
e17_open(const char *path, int flags)
{
   unsigned minor;
   (void)flags;
   if (!node_minor(path, &minor))
      e17_trap(path);
   if (minor)
      e17_n.open_render++;
   else
      e17_n.open_card++;
   if (e17_scn.fail_open) {
      errno = ENOENT;
      return -1;
   }

   struct stat st;
   const int fd = memfd_create("e17-node", MFD_CLOEXEC);
   if (fd < 0 || num_nodes == MAX_NODES || fstat(fd, &st))
      e17_trap("synthetic open");
   nodes[num_nodes].dev = st.st_dev;
   nodes[num_nodes].ino = st.st_ino;
   nodes[num_nodes].minor = minor;
   num_nodes++;
   return fd;
}

int
e17_fstat(int fd, struct stat *st)
{
   const int ret = fstat(fd, st);
   for (unsigned i = 0; !ret && i < num_nodes; i++) {
      if (nodes[i].dev == st->st_dev && nodes[i].ino == st->st_ino) {
         as_drm_node(st, nodes[i].minor);
         break;
      }
   }
   return ret;
}

int
e17_stat(const char *path, struct stat *st)
{
   unsigned minor;
   if (strncmp(path, PREFIX, strlen(PREFIX)))
      return stat(path, st);
   if (!node_minor(path, &minor)) {
      errno = ENOENT;
      return -1;
   }
   memset(st, 0, sizeof(*st));
   as_drm_node(st, minor ? e17_scn.path_minor : 0);
   return 0;
}

/* One allocation, so that freeing the device frees everything. */
static drmDevicePtr
new_device(void)
{
   struct block {
      drmDevice device;
      char *names[DRM_NODE_MAX];
      char card[sizeof(CARD)], render[sizeof(RENDER)];
      drmPciBusInfo bus;
      drmPciDeviceInfo info;
   } *b = calloc(1, sizeof(*b));
   if (!b)
      return NULL;
   strcpy(b->card, CARD);
   strcpy(b->render, RENDER);
   b->names[DRM_NODE_PRIMARY] = b->card;
   b->names[DRM_NODE_RENDER] = b->render;
   b->bus.bus = 1;
   b->info.vendor_id = 0x10de;
   b->info.device_id = 0x20b0;
   b->device.nodes = b->names;
   b->device.available_nodes = 1 << DRM_NODE_PRIMARY | 1 << DRM_NODE_RENDER;
   b->device.bustype = DRM_BUS_PCI;
   b->device.businfo.pci = &b->bus;
   b->device.deviceinfo.pci = &b->info;
   return &b->device;
}

int
e17_drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices)
{
   (void)flags;
   e17_n.enum_drm++;
   if (e17_scn.no_drm_devices)
      return 0;
   if (!devices)
      return 1;
   if (max_devices < 1)
      return 0;
   devices[0] = new_device();
   return devices[0] ? 1 : -ENOMEM;
}

int
e17_drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device)
{
   struct stat st;
   (void)flags;
   e17_n.get_device++;
   if (e17_fstat(fd, &st) || !S_ISCHR(st.st_mode) ||
       major(st.st_rdev) != DRM_MAJOR)
      return -ENODEV;
   *device = new_device();
   return *device ? 0 : -ENOMEM;
}

void
e17_drmFreeDevice(drmDevicePtr *device)
{
   free(*device);
   *device = NULL;
}

drmVersionPtr
e17_drmGetVersion(int fd)
{
   static char name[] = "nvidia-drm";
   (void)fd;
   drmVersionPtr version = calloc(1, sizeof(*version));
   if (version) {
      version->name = name;
      version->name_len = sizeof(name) - 1;
   }
   return version;
}

void
e17_drmFreeVersion(drmVersionPtr version)
{
   free(version);
}

/* The loader reads only PCI ids from sysfs; the host's is never read. */
char *
e17_os_read_file(const char *filename, size_t *size)
{
   unsigned major, minor;
   char field[8];
   const char *value = NULL;
   if (sscanf(filename, "/sys/dev/char/%u:%u/device/%7s", &major, &minor,
              field) == 3 &&
       major == DRM_MAJOR && minor == e17_scn.render_minor) {
      if (!strcmp(field, "vendor"))
         value = "0x10de";
      else if (!strcmp(field, "device"))
         value = "0x20b0";
   }
   if (!value) {
      errno = ENOENT;
      return NULL;
   }
   if (size)
      *size = strlen(value);
   return strdup(value);
}
