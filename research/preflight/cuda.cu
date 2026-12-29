// CUDA known-answer check, pinned to one allocated GPU.
// Build: nvcc -std=c++17 -arch=sm_80 cuda.cu -o cuda-check
// --uuid returns the sole visible device identity for the job wrapper only.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) check((call), #call)

static void check(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "FAIL: %s: %s: %s\n", what, cudaGetErrorName(error),
                 cudaGetErrorString(error));
    std::exit(1);
}

__global__ void affine(const std::uint32_t* in, std::uint32_t* out, std::uint32_t n) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 1664525u + 1013904223u + i;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "FAIL: usage: cuda-check --uuid | <full GPU-... UUID>\n");
        return 2;
    }

    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count != 1) {
        std::fprintf(stderr, "FAIL: expected exactly 1 visible device, found %d\n", count);
        return 1;
    }
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    char uuid[41] = "GPU-";
    int pos = 4;
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) uuid[pos++] = '-';
        const unsigned byte = static_cast<unsigned char>(prop.uuid.bytes[i]);
        std::snprintf(uuid + pos, 3, "%02x", byte);
        pos += 2;
    }
    if (std::strcmp(argv[1], "--uuid") == 0) {
        std::puts(uuid);
        return 0;
    }
    if (std::strcmp(argv[1], uuid) != 0) {
        std::fprintf(stderr, "FAIL: visible device UUID does not match the expected GPU\n");
        return 1;
    }

    char bus[32];
    int runtime = 0, driver = 0;
    CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    CHECK(cudaRuntimeGetVersion(&runtime));
    CHECK(cudaDriverGetVersion(&driver));
    std::printf("device: %s\npci bus: %s\ncompute capability: %d.%d\n", prop.name, bus,
                prop.major, prop.minor);
    std::printf("CUDA runtime API: %d.%d\nCUDA driver API: %d.%d\n", runtime / 1000,
                runtime % 1000 / 10, driver / 1000, driver % 1000 / 10);

    // Not a multiple of the block size, so the last block is partial.
    constexpr std::uint32_t n = 100003, block = 256;
    constexpr std::size_t size = n * sizeof(std::uint32_t);
    std::vector<std::uint32_t> input(n), want(n), output(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        input[i] = i * 2654435761u + 12345u;
        // CPU oracle: exact 64-bit arithmetic, then reduction modulo 2^32.
        want[i] = static_cast<std::uint32_t>(std::uint64_t{input[i]} * 1664525u + 1013904223u + i);
        output[i] = ~want[i];  // an element the readback misses cannot pass
    }

    std::uint32_t *device_in = nullptr, *device_out = nullptr;
    CHECK(cudaSetDevice(0));
    CHECK(cudaMalloc(&device_in, size));
    CHECK(cudaMalloc(&device_out, size));
    CHECK(cudaMemcpy(device_in, input.data(), size, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(device_out, 0, size));
    affine<<<(n + block - 1) / block, block>>>(device_in, device_out, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(output.data(), device_out, size, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(device_in));
    CHECK(cudaFree(device_out));

    std::uint32_t passed = 0;
    for (std::uint32_t i = 0; i < n; ++i) passed += output[i] == want[i];
    if (passed != n) {
        std::fprintf(stderr, "FAIL: %u/%u elements correct\n", passed, n);
        return 1;
    }
    std::printf("PASS: %u/%u elements correct\n", passed, n);
    return 0;
}
