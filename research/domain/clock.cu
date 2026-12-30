// E06-08 clock workload: one block of 32 lanes running the E04 recurrence in 256 segments
// whose lengths and state depend on %globaltimer. Built to clock.ptx with
// nvcc -ptx -arch=sm_80 clock.cu -o clock.ptx
// Arguments in order: out, seed, rounds. The schedule is fixed at 1048576 rounds (128 pairs
// of 8192), so rounds is unused.
// out: 32 final lane states, then for i = 0..256 the lane0 record
// [t_low, t_high, x_before_mix]; record 256 holds the final state and is not mixed.
extern "C" __global__ void __launch_bounds__(32)
chain(unsigned int *out, unsigned int seed, unsigned int rounds)
{
    const unsigned int lane = threadIdx.x;
    unsigned int x = seed + lane;
    unsigned int length = 0;
    for (unsigned int i = 0;; ++i) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
        // Lane0's timestamp and state drive every lane.
        const unsigned int low = __shfl_sync(0xffffffffu, static_cast<unsigned int>(t), 0);
        const unsigned int x0 = __shfl_sync(0xffffffffu, x, 0);
        if (lane == 0) {
            unsigned int *record = out + 32 + 3 * i;
            record[0] = low;
            record[1] = static_cast<unsigned int>(t >> 32);
            record[2] = x;
        }
        if (i == 256)
            break;
        length = (i & 1) ? 8192u - length : 2048u + ((x0 ^ low) & 4095u);
        x ^= low;
        for (unsigned int r = 0; r < length; ++r) {
            x ^= x >> 16;
            x = x * 1664525u + 1013904223u;
        }
    }
    out[lane] = x;
}
