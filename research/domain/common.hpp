// Contract between the E06-E08 host and its two recorded workloads.
#pragma once

#define VK_ENABLE_BETA_EXTENSIONS  // VK_NV_cuda_kernel_launch is provisional
#include <vulkan/vulkan.h>

#include <cstdint>

// Selected once by the host, before any gfx_/ptx_/Native initialisation.
enum class Mode { base, clock, wide, heavy };
extern Mode mode;

// Throws std::runtime_error unless result is VK_SUCCESS.
void check(VkResult result, const char* what);

// Active uint32_t output words per side:
//   base   gfx 1          ptx 32
//   clock  gfx 1+257*3    ptx 32+257*3   final state(s), then [t_low, t_high, x_before_mix]
//   wide   gfx 256*256    ptx 16*256
//   heavy  gfx 256*256    ptx 256*256
//
// output is a host-coherent STORAGE_BUFFER | SHADER_DEVICE_ADDRESS | TRANSFER_DST buffer of
// that many words. The host owns command buffer begin/end and the MEMORY_WRITE to HOST_READ
// barrier after ALL_COMMANDS; barriers between a workload's own commands belong to it.
void gfx_init(VkPhysicalDevice physical, VkDevice device, VkBuffer output);
void gfx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds);
void gfx_destroy();

void ptx_init(VkDevice device, VkBuffer output);
void ptx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds);
void ptx_destroy();
