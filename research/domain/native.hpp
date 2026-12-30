// E06-08 native compute side: the same PTX as ptx.cpp, launched through the CUDA driver API
// on a nonblocking stream of the primary context. Output is mapped pinned host memory,
// poisoned and read by the CPU as on the embedded side: no CUDA work precedes the timed launch.
#pragma once

#include "common.hpp"

#include <cuda.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

inline void cuda_check(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS)
        throw std::runtime_error(std::string(what) + ": CUresult " + std::to_string(result));
}

// Launch shape of the ptx side for the current mode, shared by both backends. The kernel
// entry is always `chain(out, seed, rounds)` with a grid x 1 x 1 grid of `block` threads.
struct PtxShape {
    const char* module;  // PTX file in the working directory
    uint32_t grid;
    uint32_t block;
    uint32_t words;  // uint32 words the kernel writes: size of the ptx output buffer
};

inline PtxShape ptx_shape() {
    switch (mode) {
        case Mode::base: return {"base.ptx", 1, 32, 32};
        // 32 final lane states, then 257 lane0 records [t_low, t_high, x_before_mix].
        case Mode::clock: return {"clock.ptx", 1, 32, 32 + 257 * 3};
        case Mode::wide: return {"wide.ptx", 16, 256, 16 * 256};
        case Mode::heavy: return {"wide.ptx", 256, 256, 256 * 256};
    }
    throw std::runtime_error("unknown mode");
}

class Native {
public:
    volatile uint32_t* words = nullptr;  // host view of the kernel's ptx_shape().words words

    void init(CUdevice device) {
        // A blocking launch would serialize the dual arms inside cuLaunchKernel.
        const char* blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
        if (blocking && std::strcmp(blocking, "0") != 0)
            throw std::runtime_error("gate failed: CUDA_LAUNCH_BLOCKING unset");
        device_ = device;
        shape_ = ptx_shape();
        int can_map = 0;
        cuda_check(cuDeviceGetAttribute(&can_map, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, device),
                   "cuDeviceGetAttribute");
        if (!can_map) throw std::runtime_error("gate failed: CUDA can map host memory");
        CUcontext context;
        cuda_check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
        cuda_check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
        cuda_check(cuModuleLoad(&module_, shape_.module), "cuModuleLoad");
        cuda_check(cuModuleGetFunction(&function_, module_, "chain"), "cuModuleGetFunction");
        cuda_check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        void* host = nullptr;
        cuda_check(cuMemHostAlloc(&host, shape_.words * sizeof(uint32_t), CU_MEMHOSTALLOC_DEVICEMAP),
                   "cuMemHostAlloc");
        words = static_cast<volatile uint32_t*>(host);
        cuda_check(cuMemHostGetDevicePointer(&output_, host, 0), "cuMemHostGetDevicePointer");

        int driver = 0;
        unsigned flags = 0;
        cuda_check(cuDriverGetVersion(&driver), "cuDriverGetVersion");
        cuda_check(cuStreamGetFlags(stream_, &flags), "cuStreamGetFlags");
        if (!(flags & CU_STREAM_NON_BLOCKING))
            throw std::runtime_error("gate failed: nonblocking CUDA stream");
        std::fprintf(stderr,
                     "host: backend=native context=primary stream_flags=0x%x cuda_driver=%d "
                     "module=%s function=chain output=mapped_pinned_host wait=poll\n",
                     flags, driver, shape_.module);
    }

    // Documented host visibility of mapped-memory writes. Call after wait() has seen the
    // stream idle, outside the timed interval.
    void synchronize() { cuda_check(cuStreamSynchronize(stream_), "cuStreamSynchronize"); }

    // Parameters and dimensions match ptx_record().
    void launch(uint32_t seed, uint32_t rounds) {
        void* params[] = {&output_, &seed, &rounds};
        cuda_check(cuLaunchKernel(function_, shape_.grid, 1, 1, shape_.block, 1, 1, 0, stream_,
                                  params, nullptr),
                   "cuLaunchKernel");
    }

    // Polls until the fence (if not null) has signalled and the stream (if `cuda`) is idle.
    // Both are polled in one loop, so neither side's wait gates the other. 2 s timeout.
    void wait(VkDevice device, VkFence fence, bool cuda) {
        using Clock = std::chrono::steady_clock;
        const Clock::time_point deadline = Clock::now() + std::chrono::seconds(2);
        bool vulkan = fence != VK_NULL_HANDLE;
        for (;;) {
            if (vulkan) {
                const VkResult result = vkGetFenceStatus(device, fence);
                if (result != VK_NOT_READY) {
                    check(result, "vkGetFenceStatus");
                    vulkan = false;
                }
            }
            if (cuda) {
                const CUresult result = cuStreamQuery(stream_);
                if (result != CUDA_ERROR_NOT_READY) {
                    cuda_check(result, "cuStreamQuery");
                    cuda = false;
                }
            }
            if (!vulkan && !cuda) return;
            if (Clock::now() >= deadline)
                throw std::runtime_error("native completion poll timed out");
        }
    }

    // Only reached with no work in flight.
    void destroy() {
        cuda_check(cuMemFreeHost(const_cast<uint32_t*>(words)), "cuMemFreeHost");
        cuda_check(cuStreamDestroy(stream_), "cuStreamDestroy");
        cuda_check(cuModuleUnload(module_), "cuModuleUnload");
        cuda_check(cuDevicePrimaryCtxRelease(device_), "cuDevicePrimaryCtxRelease");
    }

private:
    CUdevice device_ = 0;
    PtxShape shape_{};
    CUmodule module_ = nullptr;
    CUfunction function_ = nullptr;
    CUstream stream_ = nullptr;
    CUdeviceptr output_ = 0;
};
