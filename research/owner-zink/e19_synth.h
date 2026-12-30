/* E19 test-only additions to the E18 synthetic Vulkan (e18_synth.h): a fake
 * vkCreateDevice that may succeed, device-level entry points for that one
 * invented device, and an ordered log of what was asked of it. Everything is
 * invented; no CUDA command is ever callable.
 *
 * e19_vk.c defines the three objects. The test program names no Vulkan type
 * beyond E17's.
 */
#ifndef E19_SYNTH_H
#define E19_SYNTH_H

#include <stdbool.h>
#include <stdint.h>

#define E19_MAX_QUEUE_INDEX 4
#define E19_CUDA_NAMES 5
#define E19_LOG_SIZE 16384

/* Bits of e19_scenario.missing; bit i < E19_CUDA_NAMES is e19_cuda_names[i]. */
#define E19_NO_DESTROY_DEVICE (1u << E19_CUDA_NAMES)
#define E19_NO_GET_QUEUE (1u << (E19_CUDA_NAMES + 1))

#pragma GCC visibility push(default)

struct e19_queue_id {
   uint32_t family, index;
};

struct e19_scenario {
   int32_t create_result;   /* VkResult of vkCreateDevice */
   bool create_null_device; /* success without a handle */
   bool create_stale;       /* failure that still writes the handle */
   unsigned missing;        /* names vkGetDeviceProcAddr returns NULL for */
   bool no_trampoline;      /* instance lookup of vkDestroyDevice gives NULL */
   bool null_queue;         /* vkGetDeviceQueue returns NULL for null_id */
   struct e19_queue_id null_id;
   bool alias_queue;        /* and for alias_id the handle of alias_of */
   struct e19_queue_id alias_id, alias_of;
};

struct e19_counts {
   unsigned device_created;
   unsigned destroy_device;          /* through the device-level entry */
   unsigned destroy_device_instance; /* through the instance trampoline */
   unsigned get_queue;
   unsigned cuda_lookups;            /* device-level, any CUDA name */
   unsigned cuda_name[E19_CUDA_NAMES];
   unsigned time_domain_queries;
   unsigned trampoline_lookups;      /* instance lookups of vkDestroyDevice */
   unsigned shared_queues;           /* retrievals returning an earlier handle */
   /* must all stay zero */
   unsigned instance_cuda_lookups;
   unsigned wrong_route;             /* CUDA name through another GDPA pointer */
   unsigned bad_device;              /* not the created, still live device */
   unsigned cuda_order;              /* lookup out of the required order */
   unsigned instance_before_device;  /* instance destroyed with a live device */
   unsigned log_overflow;
};

extern struct e19_scenario e19_scn;
extern struct e19_counts e19_n;
extern const char *const e19_cuda_names[E19_CUDA_NAMES];
/* Comma-separated JSON objects, one per event, each with "seq" and "op". */
extern char e19_events[E19_LOG_SIZE];

/* util_dl_get_proc_address and util_dl_close for Zink, over E17's. */
struct util_dl_library;
void (*e19_dl_get_proc(struct util_dl_library *lib, const char *sym))(void);
void e19_dl_close(struct util_dl_library *lib);

#pragma GCC visibility pop

#endif /* E19_SYNTH_H */
