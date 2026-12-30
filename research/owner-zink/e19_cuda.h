/* E19 lookup of the VK_NV_cuda_kernel_launch commands on the device that Zink
 * creates. Mesa leaves these provisional commands out of its dispatch table.
 * Nothing here calls a resolved command or creates a CUDA object.
 */
#ifndef E19_CUDA_H
#define E19_CUDA_H

#include <stdbool.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

/* Valid only for the device they were resolved on. */
struct e19_cuda {
   PFN_vkCreateCudaModuleNV create_module;
   PFN_vkCreateCudaFunctionNV create_function;
   PFN_vkCmdCudaLaunchKernelNV launch;
   PFN_vkDestroyCudaModuleNV destroy_module;
   PFN_vkDestroyCudaFunctionNV destroy_function;
};

/* All five or none: stops at the first missing command and leaves out zeroed. */
static inline bool e19_resolve(PFN_vkGetDeviceProcAddr gpa, VkDevice device,
                               struct e19_cuda *out)
{
   if (!out)
      return false;
   memset(out, 0, sizeof(*out));
   if (!gpa || !device)
      return false;

   struct e19_cuda cuda;
#define E19_LOAD(field, name)                                  \
   do {                                                        \
      cuda.field = (PFN_vk##name)gpa(device, "vk" #name);      \
      if (!cuda.field)                                         \
         return false;                                         \
   } while (0)
   E19_LOAD(create_module, CreateCudaModuleNV);
   E19_LOAD(create_function, CreateCudaFunctionNV);
   E19_LOAD(launch, CmdCudaLaunchKernelNV);
   E19_LOAD(destroy_module, DestroyCudaModuleNV);
   E19_LOAD(destroy_function, DestroyCudaFunctionNV);
#undef E19_LOAD

   *out = cuda;
   return true;
}

#endif /* E19_CUDA_H */
