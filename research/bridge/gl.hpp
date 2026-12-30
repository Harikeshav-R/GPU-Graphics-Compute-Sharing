// E11 native EGL OpenGL graphics side: one fragment runs the E07 base graphics chain into a
// one-word SSBO. No interop and no synchronization with the Vulkan or CUDA objects.
// Call everything from one thread; failures throw std::runtime_error.
#pragma once

#include <cstdint>

namespace bridge {

// Surfaceless desktop GL context on the device whose UUID is the 16 bytes at cuda_uuid,
// verified on both the EGL device and the live context. Requires cuInit.
void init_gl(const unsigned char* cuda_uuid);

// Poisons the output, sets the final seed and rounds, and drains the context. Outside timing.
void prepare_gl(uint32_t seed, uint32_t rounds);

// Draw, memory barrier, fence, flush.
void submit_gl();

// Blocks until the submitted draw completes; 2 s timeout.
void wait_gl();

// Output word of the last completed draw. Outside timing.
uint32_t read_gl();

// Only with no work in flight.
void destroy_gl();

}  // namespace bridge
