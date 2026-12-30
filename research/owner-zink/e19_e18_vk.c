/* E19 test-only, for the E18 regression cases on the E19 build: E18's fake
 * (staged unchanged as e18_vk_layer.c) plus the one thing E19 requires before an
 * opted-in creation, an instance-level vkDestroyDevice. Creation still always
 * fails, so it is never called. Reached through e19_seam_tail.h.
 */
#include "e18_vk_layer.c"

#include "e19_synth.h"

static VKAPI_ATTR void VKAPI_CALL
unreachable_destroy_device(VkDevice device, const VkAllocationCallbacks *alloc)
{
   e17_n.bad_args++;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
regression_get_instance_proc(VkInstance instance, const char *name)
{
   const PFN_vkVoidFunction base = e18_get_instance_proc(instance, name);
   if (instance && !strcmp(name, "vkDestroyDevice"))
      return (PFN_vkVoidFunction)unreachable_destroy_device;
   return base;
}

util_dl_proc
e19_dl_get_proc(struct util_dl_library *lib, const char *sym)
{
   const util_dl_proc base = e17_dl_get_proc(lib, sym);
   return strcmp(sym, "vkGetInstanceProcAddr")
             ? base
             : (util_dl_proc)regression_get_instance_proc;
}

void
e19_dl_close(struct util_dl_library *lib)
{
   e17_dl_close(lib);
}
