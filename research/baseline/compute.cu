// E01 stock baseline, CUDA worker: eight integer-recurrence kernels queued on one
// nonblocking stream, timed by a pair of events around the whole batch.
// Build: nvcc -std=c++17 -O2 -arch=sm_80 compute.cu -o compute
#include "worker.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define CUDA_CHECK(call) cudaCheck((call), #call)

namespace {

constexpr std::uint32_t kTag = 0x43550001u;
constexpr unsigned kElements = 1u << 20;
constexpr unsigned kBlock = 256;
static_assert(kElements % kBlock == 0, "the grid must cover the slot exactly");

void cudaCheck(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "compute: %s: %s\n", cudaGetErrorName(error), cudaGetErrorString(error));
    workerFail(what);
}

__global__ void recurrence(std::uint32_t* out, std::uint32_t frame, std::uint32_t rounds) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t x = i ^ (frame * 0x9e3779b9u) ^ kTag;
#pragma unroll 1
    for (std::uint32_t j = 0; j < rounds; ++j) x = x * 1664525u + 1013904223u;
    out[i] = x;
}

}  // namespace

struct Worker {
    static constexpr std::uint32_t tag = kTag;
    static constexpr unsigned elements = kElements;

    explicit Worker(const char* uuid) {
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        if (count != 1) workerFail("compute: expected exactly one visible CUDA device");
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        char actual[41] = "GPU-";
        int pos = 4;
        for (int i = 0; i < 16; ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10) actual[pos++] = '-';
            const unsigned byte = static_cast<unsigned char>(prop.uuid.bytes[i]);
            std::snprintf(actual + pos, 3, "%02x", byte);
            pos += 2;
        }
        if (std::strcmp(uuid, actual) != 0)
            workerFail("compute: CUDA device UUID does not match the expected GPU");

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&output, std::size_t{slots} * elements * sizeof(std::uint32_t)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
    }

    // Short mode differs only in the round count the caller passes.
    std::uint64_t run(std::uint32_t first, std::uint32_t rounds, bool /*shortMode*/) {
        CUDA_CHECK(cudaEventRecord(begin, stream));
        for (unsigned slot = 0; slot < slots; ++slot) {
            recurrence<<<elements / kBlock, kBlock, 0, stream>>>(
                output + std::size_t{slot} * elements, first + slot, rounds);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        if (!(ms > 0.0f)) workerFail("compute: elapsed device time is not positive");
        return static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6 + 0.5);
    }

    void read(unsigned slot, std::uint32_t* host) {
        CUDA_CHECK(cudaMemcpy(host, output + std::size_t{slot} * elements,
                              elements * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    }

    ~Worker() {
        CUDA_CHECK(cudaEventDestroy(end));
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(output));
    }

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

  private:
    std::uint32_t* output = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
};

int main(int argc, char** argv) { return serve<Worker>(argc, argv); }
