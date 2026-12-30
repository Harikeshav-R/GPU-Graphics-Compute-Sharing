#include <stdint.h>

/* out[i] = f^rounds(s + i), i < 32, f(x) = (x ^ x >> 16) * 1664525 + 1013904223 mod 2^32.
 * Lane 0 is the graphics word; lanes 0..31 are the compute words. */
void chain32(uint32_t s, uint32_t rounds, uint32_t out[32]) {
    uint32_t x[32];
    for (int i = 0; i < 32; ++i) x[i] = s + (uint32_t)i;
    for (uint32_t r = 0; r < rounds; ++r)
        for (int i = 0; i < 32; ++i) x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
    for (int i = 0; i < 32; ++i) out[i] = x[i];
}
