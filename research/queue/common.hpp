// Contract between the E03 host and its two recorded workloads.
#pragma once

#define VK_ENABLE_BETA_EXTENSIONS  // VK_NV_cuda_kernel_launch is provisional
#include <vulkan/vulkan.h>

#include <cstdint>

// Throws std::runtime_error unless result is VK_SUCCESS.
void check(VkResult result, const char* what);

// output is a host-coherent STORAGE_BUFFER | SHADER_DEVICE_ADDRESS buffer:
// uint32_t[1] for gfx, uint32_t[32] for ptx. The host owns command buffer
// begin/end and the shader-write to host-read barrier.
void gfx_init(VkDevice device, VkBuffer output);
void gfx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds);
void gfx_destroy();

void ptx_init(VkDevice device, VkBuffer output);
void ptx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds);
void ptx_destroy();
