// E03 PTX workload: one block of 32 lanes. Built to kernel.ptx with
// nvcc -ptx -arch=sm_80 kernel.cu -o kernel.ptx
// ptx.cpp passes the arguments in this order: out, seed, rounds.
extern "C" __global__ void __launch_bounds__(32)
chain(unsigned int *out, unsigned int seed, unsigned int rounds)
{
    unsigned int x = seed + threadIdx.x;
    for (unsigned int i = 0; i < rounds; ++i) {
        x ^= x >> 16;
        x = x * 1664525u + 1013904223u;
    }
    out[threadIdx.x] = x;
}
