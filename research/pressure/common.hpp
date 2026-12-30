// Contract between the E09 host and its two recorded workloads.
#pragma once

#define VK_ENABLE_BETA_EXTENSIONS  // VK_NV_cuda_kernel_launch is provisional
#include <vulkan/vulkan.h>

#include <cstdint>

// Throws std::runtime_error unless result is VK_SUCCESS.
void check(VkResult result, const char* what);

// Where the gfx side's attachment transition and copy run:
//   Inline      in the draw command buffer, inside the timed interval with the copy
//   Transition  the transition with the draw; copy and host barrier in the readback buffer
//   Deferred    transition, copy and host barrier in the readback buffer
enum class Path { Inline, Transition, Deferred };

// Both sides' output buffers are host-coherent STORAGE_BUFFER | SHADER_DEVICE_ADDRESS |
// TRANSFER_DST. The host owns command buffer begin/end and, for ptx, the MEMORY_WRITE to
// HOST_READ barrier after ALL_COMMANDS. Every gfx barrier belongs to the graphics side.
void gfx_init(VkPhysicalDevice physical, VkDevice device, VkBuffer output);
// The image is width x width. draw and readback are both begun, go to the same gfx queue in
// that order, and Path::Inline leaves readback empty (the host does not submit it).
void gfx_record(VkCommandBuffer draw, VkCommandBuffer readback, uint32_t seed, uint32_t rounds,
                uint32_t width, Path path);
void gfx_destroy();

void ptx_init(VkDevice device, VkBuffer output);
void ptx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds, uint32_t blocks,
                uint32_t shared);
void ptx_destroy();
