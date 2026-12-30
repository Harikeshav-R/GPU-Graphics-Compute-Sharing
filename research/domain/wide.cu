// E06-08 wide/heavy workload: blocks of 256 threads (16 blocks wide, 256 heavy), one E04
// chain per thread. Built to wide.ptx with
// nvcc -ptx -arch=sm_80 wide.cu -o wide.ptx
// Arguments in order: out, seed, rounds. out[i] = x ^ i for global thread index i.
extern "C" __global__ void __launch_bounds__(256)
chain(unsigned int *out, unsigned int seed, unsigned int rounds)
{
    const unsigned int i = blockIdx.x * 256u + threadIdx.x;
    unsigned int x = seed + (i & 255u);
    for (unsigned int r = 0; r < rounds; ++r) {
        x ^= x >> 16;
        x = x * 1664525u + 1013904223u;
    }
    out[i] = x ^ i;
}
