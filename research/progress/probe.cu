// E02 progress probe: one warp runs a dependent integer recurrence while lane 0
// records device time and SM id between fixed-size segments. With dual=1 an
// identical peer chain (seed + 1) is submitted 3 ms later on a second stream.
// Build: nvcc -std=c++17 -O2 -arch=sm_80 probe.cu -o probe
//
// stdin/stdout protocol: READY; "seed 512 dual" -> ARMED; "G" -> DONE <ns>
// (primary chain's CUDA event time); "V" -> one "S t0 sm0 ... t8192 sm8192"
// line per chain (absolute %globaltimer, %smid), then VERIFIED.
#include "../baseline/worker.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define CUDA_CHECK(call) cudaCheck((call), #call)

namespace {

constexpr std::uint32_t kTag = 0x50520001u;
constexpr std::uint32_t kSegments = 8192;
constexpr std::uint32_t kRounds = 512;  // recurrence steps per segment
constexpr std::uint32_t kSamples = kSegments + 1;
constexpr unsigned kLanes = 32;
constexpr unsigned kChains = 2;

struct Chain {
    std::uint64_t time[kSamples];
    std::uint32_t sm[kSamples];
    std::uint32_t state[kSamples];  // lane 0 state at each checkpoint
    std::uint32_t last[kLanes];     // final state of every lane
};

void cudaCheck(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "probe: %s: %s\n", cudaGetErrorName(error), cudaGetErrorString(error));
    workerFail(what);
}

// Volatile PTX reads and volatile stores keep one sample per segment, in order.
__device__ void checkpoint(volatile Chain* out, std::uint32_t k, std::uint32_t x) {
    if (threadIdx.x != 0) return;
    std::uint64_t time;
    std::uint32_t sm;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time)::"memory");
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)::"memory");
    out->time[k] = time;
    out->sm[k] = sm;
    out->state[k] = x;
}

__global__ void chain(Chain* out, std::uint32_t seed) {
    std::uint32_t x = threadIdx.x ^ (seed * 0x9e3779b9u) ^ kTag;
    checkpoint(out, 0, x);
#pragma unroll 1
    for (std::uint32_t k = 1; k <= kSegments; ++k) {
        // Each step is its own volatile instruction so none can be composed away.
#pragma unroll 1
        for (std::uint32_t j = 0; j < kRounds; ++j)
            asm volatile("mad.lo.u32 %0, %1, 1664525, 1013904223;" : "=r"(x) : "r"(x));
        checkpoint(out, k, x);
    }
    out->last[threadIdx.x] = x;
}

// Lane 0 is checked at every checkpoint and every lane at the end, against the
// CPU's binary-powered affine map. Every time and SM id must be written, and times
// must be nondecreasing (ties allowed) with a nonzero span over the chain.
void verify(const Chain& result, std::uint32_t seed) {
    const std::uint32_t initial = (seed * 0x9e3779b9u) ^ kTag;
    for (std::uint32_t k = 0; k < kSamples; ++k) {
        const Oracle at(k * kRounds);
        if (result.state[k] != initial * at.multiplier + at.offset) {
            std::fprintf(stderr, "Mismatch seed=%u checkpoint=%u\n", seed, k);
            workerFail("probe: incorrect checkpoint state");
        }
        if (!result.time[k] || result.time[k] == UINT64_MAX ||
            (k && result.time[k] < result.time[k - 1])) {
            std::fprintf(stderr, "Bad time seed=%u checkpoint=%u\n", seed, k);
            workerFail("probe: missing or nonmonotone timestamp");
        }
        if (result.sm[k] == UINT32_MAX) {
            std::fprintf(stderr, "Bad SM seed=%u checkpoint=%u\n", seed, k);
            workerFail("probe: missing SM id");
        }
    }
    if (result.time[kSamples - 1] == result.time[0]) {
        std::fprintf(stderr, "Bad time seed=%u span=0\n", seed);
        workerFail("probe: timer did not advance");
    }
    const Oracle final(kSegments * kRounds);
    for (unsigned lane = 0; lane < kLanes; ++lane)
        if (result.last[lane] != (lane ^ initial) * final.multiplier + final.offset)
            workerFail("probe: incorrect final state");
}

class Probe {
  public:
    explicit Probe(const char* uuid) {
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        if (count != 1) workerFail("probe: expected exactly one visible CUDA device");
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
            workerFail("probe: CUDA device UUID does not match the expected GPU");

        int mps = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&mps, cudaDevAttrMpsEnabled, 0));
        if (mps) workerFail("probe: MPS invalidates separate-context control");
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&device, kChains * sizeof(Chain)));
        for (cudaStream_t& stream : streams)
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
    }

    // All-ones marks a slot as unwritten, so neither an earlier trial's sample nor
    // a skipped store can be accepted.
    void arm() {
        CUDA_CHECK(cudaMemset(device, 0xff, kChains * sizeof(Chain)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Returns the primary chain's device time; the peer is not timed.
    std::uint64_t run(std::uint32_t seed, bool dual) {
        CUDA_CHECK(cudaEventRecord(begin, streams[0]));
        launch(0, seed);
        CUDA_CHECK(cudaEventRecord(end, streams[0]));
        if (dual) {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            launch(1, seed + 1);
        }
        for (cudaStream_t stream : streams) CUDA_CHECK(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        if (!(ms > 0.0f)) workerFail("probe: elapsed device time is not positive");
        return static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6 + 0.5);
    }

    void read(Chain* host, unsigned chains) {
        CUDA_CHECK(cudaMemcpy(host, device, chains * sizeof(Chain), cudaMemcpyDeviceToHost));
    }

    ~Probe() {
        CUDA_CHECK(cudaEventDestroy(end));
        CUDA_CHECK(cudaEventDestroy(begin));
        for (cudaStream_t stream : streams) CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(device));
    }

    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;

  private:
    void launch(unsigned index, std::uint32_t seed) {
        chain<<<1, kLanes, 0, streams[index]>>>(device + index, seed);
        CUDA_CHECK(cudaGetLastError());
    }

    Chain* device = nullptr;
    cudaStream_t streams[kChains] = {};
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) workerFail("expected device UUID");
    Probe probe(argv[1]);
    std::vector<Chain> results(kChains);
    std::puts("READY");
    std::fflush(stdout);
    for (;;) {
        unsigned seed, rounds, dual;
        const int fields = std::scanf("%u%u%u", &seed, &rounds, &dual);
        if (fields == EOF && std::feof(stdin)) return 0;
        if (fields != 3 || rounds != kRounds || dual > 1) workerFail("probe: bad batch command");
        probe.arm();
        std::puts("ARMED");
        std::fflush(stdout);
        char command;
        if (std::scanf(" %c", &command) != 1 || command != 'G') workerFail("missing release");
        const std::uint64_t ns = probe.run(seed, dual != 0);
        std::printf("DONE %llu\n", static_cast<unsigned long long>(ns));
        std::fflush(stdout);
        if (std::scanf(" %c", &command) != 1 || command != 'V') workerFail("missing verify");
        const unsigned chains = 1 + dual;
        probe.read(results.data(), chains);
        for (unsigned i = 0; i < chains; ++i) verify(results[i], seed + i);
        for (unsigned i = 0; i < chains; ++i) {
            std::putchar('S');
            for (std::uint32_t k = 0; k < kSamples; ++k)
                std::printf(" %llu %u", static_cast<unsigned long long>(results[i].time[k]),
                            results[i].sm[k]);
            std::putchar('\n');
            std::fflush(stdout);
        }
        std::puts("VERIFIED");
        std::fflush(stdout);
    }
}
