// E10 placement probe: ../domain/wide.cu with lane 0 of each block sampling SM and global
// timer around its recurrence. Diagnostic only; timed rows use the uninstrumented wide.ptx.
// The empty-effect moves on x make the loop depend on a point after the first sample and be
// complete before the second; build.sh checks the order in the SASS.
#include "probe.hpp"

extern "C" __global__ void __launch_bounds__(256)
chain(unsigned int *out, unsigned int seed, unsigned int rounds)
{
    const unsigned int i = blockIdx.x * 256u + threadIdx.x;
    unsigned int x = seed + (i & 255u);
    unsigned int sm0 = 0;
    unsigned long long t0 = 0;
    if (threadIdx.x == 0) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm0)::"memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)::"memory");
    }
    asm volatile("mov.u32 %0, %0;" : "+r"(x)::"memory");
    for (unsigned int r = 0; r < rounds; ++r) {
        x ^= x >> 16;
        x = x * 1664525u + 1013904223u;
    }
    asm volatile("mov.u32 %0, %0;" : "+r"(x)::"memory");
    if (threadIdx.x == 0) {
        unsigned int sm1, bytes;
        unsigned long long t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)::"memory");
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm1)::"memory");
        asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
        ProbeRecord *record = reinterpret_cast<ProbeRecord *>(out + kProbeOffsetWords) + blockIdx.x;
        *record = {sm0, sm1, bytes, 0, t0, t1};
    }
    out[i] = x ^ i;
}
