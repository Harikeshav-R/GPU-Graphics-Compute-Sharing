/* E19 test-only fake Vulkan. It layers over E18's (staged unchanged as
 * e18_vk_layer.c), which layers over E17's. Zink reaches it through
 * e19_dl_get_proc and e19_dl_close (e19_seam_tail.h). vkCreateDevice can succeed
 * and returns an opaque token that only this file understands. The CUDA commands
 * it hands out abort if called.
 *
 * Zink is stopped by its own check: VK_EXT_calibrated_timestamps is advertised
 * without a device time domain, so screen creation fails after the queues and
 * the CUDA commands are set up and takes its ordinary teardown. No screen,
 * context or rendering ever exists.
 */
#include "e18_vk_layer.c"

#include "e19_synth.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

struct e19_scenario e19_scn = {.create_result = VK_SUCCESS};
struct e19_counts e19_n;
char e19_events[E19_LOG_SIZE];

const char *const e19_cuda_names[E19_CUDA_NAMES] = {
   "vkCreateCudaModuleNV",    "vkCreateCudaFunctionNV",
   "vkCmdCudaLaunchKernelNV", "vkDestroyCudaModuleNV",
   "vkDestroyCudaFunctionNV",
};

static char obj_device, obj_decoy, obj_queue[E18_MAX_FAMILIES][E19_MAX_QUEUE_INDEX];
#define DEVICE_HANDLE ((VkDevice)(void *)&obj_device)
#define DECOY_HANDLE ((VkDevice)(void *)&obj_decoy)
static bool device_live;

__attribute__((format(printf, 2, 3))) static void
event(const char *op, const char *fmt, ...)
{
   static unsigned seq;
   static size_t used;
   char body[1024];
   va_list ap;
   va_start(ap, fmt);
   const int b = vsnprintf(body, sizeof(body), fmt, ap);
   va_end(ap);
   const int n = snprintf(e19_events + used, sizeof(e19_events) - used,
                          "%s{\"seq\":%u,\"op\":\"%s\"%s}", seq ? "," : "", seq, op,
                          body);
   if (b < 0 || (size_t)b >= sizeof(body) || n < 0 ||
       (size_t)n >= sizeof(e19_events) - used) {
      e19_n.log_overflow++;
      return;
   }
   used += (size_t)n;
   seq++;
}

/* "D1" the created device, "X?" anything else; counts misuse. */
static const char *
device_token(VkDevice device)
{
   if (device != DEVICE_HANDLE || !device_live) {
      e19_n.bad_device++;
      return device == DEVICE_HANDLE ? "D1" : "X?";
   }
   return "D1";
}

/* Typed traps, never to be called. Each body stores its own number, so that no
 * two can be folded into one address. */
static volatile unsigned trapped;
#define TRAP(number, name)                                             \
   do {                                                                \
      trapped = (number);                                              \
      fprintf(stderr, "e19: CUDA command called: %s\n", #name);        \
      abort();                                                         \
   } while (0)

static VKAPI_ATTR VkResult VKAPI_CALL
trap_create_module(VkDevice d, const VkCudaModuleCreateInfoNV *i,
                   const VkAllocationCallbacks *a, VkCudaModuleNV *o)
{
   TRAP(1, vkCreateCudaModuleNV);
}

static VKAPI_ATTR VkResult VKAPI_CALL
trap_create_function(VkDevice d, const VkCudaFunctionCreateInfoNV *i,
                     const VkAllocationCallbacks *a, VkCudaFunctionNV *o)
{
   TRAP(2, vkCreateCudaFunctionNV);
}

static VKAPI_ATTR void VKAPI_CALL
trap_launch(VkCommandBuffer c, const VkCudaLaunchInfoNV *i)
{
   TRAP(3, vkCmdCudaLaunchKernelNV);
}

static VKAPI_ATTR void VKAPI_CALL
trap_destroy_module(VkDevice d, VkCudaModuleNV m, const VkAllocationCallbacks *a)
{
   TRAP(4, vkDestroyCudaModuleNV);
}

static VKAPI_ATTR void VKAPI_CALL
trap_destroy_function(VkDevice d, VkCudaFunctionNV f, const VkAllocationCallbacks *a)
{
   TRAP(5, vkDestroyCudaFunctionNV);
}

static void
destroy_common(VkDevice device, const VkAllocationCallbacks *alloc, const char *via)
{
   BAD_IF(alloc);
   event("destroy_device", ",\"dev\":\"%s\",\"via\":\"%s\"", device_token(device), via);
   if (device == DEVICE_HANDLE)
      device_live = false;
}

static VKAPI_ATTR void VKAPI_CALL
e19_destroy_device(VkDevice device, const VkAllocationCallbacks *alloc)
{
   e19_n.destroy_device++;
   destroy_common(device, alloc, "device");
}

static VKAPI_ATTR void VKAPI_CALL
e19_destroy_device_instance(VkDevice device, const VkAllocationCallbacks *alloc)
{
   e19_n.destroy_device_instance++;
   destroy_common(device, alloc, "instance");
}

static bool
same_queue(struct e19_queue_id id, uint32_t family, uint32_t index)
{
   return id.family == family && id.index == index;
}

/* The JSON token of the queue object a handle points at. */
static void
queue_token(char *token, size_t size, VkQueue queue)
{
   snprintf(token, size, "%s", queue ? "\"X?\"" : "null");
   for (uint32_t f = 0; f < E18_MAX_FAMILIES; f++)
      for (uint32_t i = 0; i < E19_MAX_QUEUE_INDEX; i++)
         if (queue == (VkQueue)(void *)&obj_queue[f][i])
            snprintf(token, size, "\"Q%u.%u\"", f, i);
}

/* Counts non-null handles that an earlier retrieval already returned. */
static void
note_returned(VkQueue queue)
{
   static VkQueue returned[8];
   static unsigned n;
   if (!queue)
      return;
   for (unsigned i = 0; i < n; i++) {
      if (returned[i] == queue) {
         e19_n.shared_queues++;
         return;
      }
   }
   if (n < LEN(returned))
      returned[n++] = queue;
   else
      e17_n.bad_args++;
}

static VKAPI_ATTR void VKAPI_CALL
e19_get_queue(VkDevice device, uint32_t family, uint32_t index, VkQueue *out)
{
   e19_n.get_queue++;
   const char *dev = device_token(device);
   *out = VK_NULL_HANDLE;
   if (family >= E18_MAX_FAMILIES || index >= E19_MAX_QUEUE_INDEX) {
      e17_n.bad_args++;
      return;
   }

   if (!(e19_scn.null_queue && same_queue(e19_scn.null_id, family, index))) {
      struct e19_queue_id id = {family, index};
      if (e19_scn.alias_queue && same_queue(e19_scn.alias_id, family, index))
         id = e19_scn.alias_of;
      *out = (VkQueue)(void *)&obj_queue[id.family][id.index];
   }
   char token[32];
   queue_token(token, sizeof(token), *out);
   note_returned(*out);
   event("get_queue", ",\"dev\":\"%s\",\"family\":%u,\"index\":%u,\"queue\":%s", dev,
         family, index, token);
}

/* There are three vkGetDeviceProcAddr pointers. Only the one the loader library
 * exports (e19_get_device_proc) may resolve CUDA commands; the ones returned by
 * a lookup of "vkGetDeviceProcAddr" itself are these. The generated device
 * table stores the self-lookup one and never calls it, and Zink calls neither,
 * so a CUDA name arriving here is a wrong route.
 */
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
e19_get_device_proc(VkDevice device, const char *name);

static PFN_vkVoidFunction
other_route(VkDevice device, const char *name, const char *route)
{
   if (!strstr(name, "Cuda"))
      return e19_get_device_proc(device, name);
   e19_n.wrong_route++;
   event("gdpa_wrong_route", ",\"route\":\"%s\",\"name\":\"%.64s\"", route, name);
   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
self_get_device_proc(VkDevice device, const char *name)
{
   return other_route(device, name, "self");
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
instance_get_device_proc(VkDevice device, const char *name)
{
   return other_route(device, name, "instance");
}

/* The JSON token of a returned function, found by its address alone: the name
 * that was asked for plays no part. */
static const char *
function_token(PFN_vkVoidFunction fn)
{
   const struct {
      PFN_vkVoidFunction fn;
      const char *token;
   } known[] = {
      {(PFN_vkVoidFunction)trap_create_module, "\"device:vkCreateCudaModuleNV\""},
      {(PFN_vkVoidFunction)trap_create_function, "\"device:vkCreateCudaFunctionNV\""},
      {(PFN_vkVoidFunction)trap_launch, "\"device:vkCmdCudaLaunchKernelNV\""},
      {(PFN_vkVoidFunction)trap_destroy_module, "\"device:vkDestroyCudaModuleNV\""},
      {(PFN_vkVoidFunction)trap_destroy_function, "\"device:vkDestroyCudaFunctionNV\""},
      {(PFN_vkVoidFunction)e19_destroy_device, "\"device:vkDestroyDevice\""},
      {(PFN_vkVoidFunction)e19_get_queue, "\"device:vkGetDeviceQueue\""},
      {(PFN_vkVoidFunction)e19_destroy_device_instance, "\"instance:vkDestroyDevice\""},
   };
   if (!fn)
      return "null";
   for (unsigned i = 0; i < LEN(known); i++)
      if (known[i].fn == fn)
         return known[i].token;
   return "\"X?\"";
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
e19_get_device_proc(VkDevice device, const char *name)
{
   static const PFN_vkVoidFunction cuda[E19_CUDA_NAMES] = {
      (PFN_vkVoidFunction)trap_create_module,
      (PFN_vkVoidFunction)trap_create_function,
      (PFN_vkVoidFunction)trap_launch,
      (PFN_vkVoidFunction)trap_destroy_module,
      (PFN_vkVoidFunction)trap_destroy_function,
   };
   const bool is_cuda = strstr(name, "Cuda") != NULL;
   PFN_vkVoidFunction fn = NULL;

   if (device != DEVICE_HANDLE || !device_live) {
      event("gdpa", ",\"dev\":\"%s\",\"name\":\"%.64s\",\"fp\":null",
            device_token(device), name);
      return NULL;
   }
   if (!strcmp(name, "vkGetDeviceProcAddr"))
      return (PFN_vkVoidFunction)self_get_device_proc;
   if (!strcmp(name, "vkDestroyDevice")) {
      if (!(e19_scn.missing & E19_NO_DESTROY_DEVICE))
         fn = (PFN_vkVoidFunction)e19_destroy_device;
   } else if (!strcmp(name, "vkGetDeviceQueue")) {
      if (!(e19_scn.missing & E19_NO_GET_QUEUE))
         fn = (PFN_vkVoidFunction)e19_get_queue;
   } else if (is_cuda) {
      unsigned i = 0;
      while (i < E19_CUDA_NAMES && strcmp(name, e19_cuda_names[i]))
         i++;
      /* exactly the required names, once each, in order */
      e19_n.cuda_order += i != e19_n.cuda_lookups;
      e19_n.cuda_lookups++;
      if (i < E19_CUDA_NAMES) {
         e19_n.cuda_name[i]++;
         if (!(e19_scn.missing & (1u << i)))
            fn = cuda[i];
      }
   } else {
      /* every other device command is absent: calling one would crash */
      return NULL;
   }

   event("gdpa", ",\"dev\":\"D1\",\"name\":\"%.64s\",\"fp\":%s", name,
         function_token(fn));
   return fn;
}

/* E18's list plus calibrated timestamps; one E18 (and E17) call per call. */
static VKAPI_ATTR VkResult VKAPI_CALL
e19_device_extensions(VkPhysicalDevice pdev, const char *layer, uint32_t *count,
                      VkExtensionProperties *out)
{
   VkExtensionProperties list[E18_MAX_NAMES];
   uint32_t n = E18_MAX_NAMES - 1;
   (void)e18_device_extensions(pdev, layer, &n, list);
   memset(&list[n], 0, sizeof(list[n]));
   strcpy(list[n].extensionName, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
   list[n++].specVersion = 2;
   return reply(count, out, list, n, sizeof(list[0]));
}

/* One domain, not the device's: Mesa asserts on zero. */
static VKAPI_ATTR VkResult VKAPI_CALL
e19_time_domains(VkPhysicalDevice pdev, uint32_t *count, VkTimeDomainKHR *out)
{
   static const VkTimeDomainKHR domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
   check_pdev(pdev);
   e19_n.time_domain_queries++;
   event("time_domains", ",\"fill\":%s", out ? "true" : "false");
   return reply(count, out, &domain, 1, sizeof(domain));
}

static VKAPI_ATTR VkResult VKAPI_CALL
e19_create_device(VkPhysicalDevice pdev, const VkDeviceCreateInfo *info,
                  const VkAllocationCallbacks *alloc, VkDevice *out)
{
   /* E18 records the request and E17 counts it; their result is replaced. */
   (void)e18_create_device(pdev, info, alloc, out);
   const VkResult result = (VkResult)e19_scn.create_result;
   const bool handle = result == VK_SUCCESS && !e19_scn.create_null_device;
   /* after an error the output is undefined: stale keeps a dead D1 in it */
   const bool written = handle || (result != VK_SUCCESS && e19_scn.create_stale);
   const char *device = "null";
   if (out)
      *out = written ? DEVICE_HANDLE : VK_NULL_HANDLE;
   if (out && *out)
      device = *out == DEVICE_HANDLE ? "\"D1\"" : "\"X?\"";
   if (handle) {
      device_live = true;
      e19_n.device_created++;
   }
   bool cuda_feature = false;
   for (const VkBaseInStructure *s = info ? info->pNext : NULL; s; s = s->pNext) {
      if (s->sType == CUDA_FEATURES)
         cuda_feature =
            ((const VkPhysicalDeviceCudaKernelLaunchFeaturesNV *)(const void *)s)
               ->cudaKernelLaunchFeatures == VK_TRUE;
   }

   char queues[256] = "", names[768] = "";
   size_t q = 0, x = 0;
   for (uint32_t i = 0; info && i < info->queueCreateInfoCount && q < sizeof(queues); i++)
      q += (size_t)snprintf(queues + q, sizeof(queues) - q,
                            "%s{\"family\":%u,\"count\":%u}", i ? "," : "",
                            info->pQueueCreateInfos[i].queueFamilyIndex,
                            info->pQueueCreateInfos[i].queueCount);
   for (uint32_t i = 0; info && i < info->enabledExtensionCount && x < sizeof(names); i++)
      x += (size_t)snprintf(names + x, sizeof(names) - x, "%s\"%.64s\"", i ? "," : "",
                            info->ppEnabledExtensionNames[i]);
   event("create_device",
         ",\"result\":%d,\"device\":%s,\"queues\":[%s],\"extensions\":[%s],"
         "\"cuda_feature\":%s",
         (int)result, device, queues, names,
         cuda_feature ? "true" : "false");
   return result;
}

static VKAPI_ATTR void VKAPI_CALL
e19_destroy_instance(VkInstance instance, const VkAllocationCallbacks *alloc)
{
   e19_n.instance_before_device += device_live;
   event("destroy_instance", "%s", "");
   destroy_instance(instance, alloc);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
e19_get_instance_proc(VkInstance instance, const char *name)
{
   const PFN_vkVoidFunction base = e18_get_instance_proc(instance, name);
   if (strstr(name, "Cuda")) {
      e19_n.instance_cuda_lookups++;
      event("gipa", ",\"name\":\"%.64s\",\"fp\":null", name);
      return NULL;
   }
   if (instance && !strcmp(name, "vkDestroyDevice")) {
      e19_n.trampoline_lookups++;
      const PFN_vkVoidFunction fn =
         e19_scn.no_trampoline ? NULL
                               : (PFN_vkVoidFunction)e19_destroy_device_instance;
      event("gipa", ",\"name\":\"vkDestroyDevice\",\"fp\":%s", function_token(fn));
      return fn;
   }
   if (instance && !strcmp(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"))
      return (PFN_vkVoidFunction)e19_time_domains;
   if (!base)
      return NULL;
   if (!strcmp(name, "vkEnumerateDeviceExtensionProperties"))
      return (PFN_vkVoidFunction)e19_device_extensions;
   if (!strcmp(name, "vkCreateDevice"))
      return (PFN_vkVoidFunction)e19_create_device;
   if (!strcmp(name, "vkDestroyInstance"))
      return (PFN_vkVoidFunction)e19_destroy_instance;
   if (!strcmp(name, "vkGetDeviceProcAddr"))
      return (PFN_vkVoidFunction)instance_get_device_proc;
   return base;
}

util_dl_proc
e19_dl_get_proc(struct util_dl_library *lib, const char *sym)
{
   const util_dl_proc base = e17_dl_get_proc(lib, sym);
   if (!strcmp(sym, "vkGetInstanceProcAddr"))
      return (util_dl_proc)e19_get_instance_proc;
   if (!strcmp(sym, "vkGetDeviceProcAddr"))
      return (util_dl_proc)e19_get_device_proc;
   return base;
}

void
e19_dl_close(struct util_dl_library *lib)
{
   event("dl_close", "%s", "");
   e17_dl_close(lib);
}
