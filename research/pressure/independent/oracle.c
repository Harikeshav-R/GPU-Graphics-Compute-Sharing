/* The E04 chain for 256 consecutive lanes (lane i starts at seed + i), written from
 * domain/wide.cu and domain/wide.frag. Output index xor is applied by the reducer. */
#include <stdint.h>

void chain256(uint32_t seed, uint32_t rounds, uint32_t out[256]) {
    uint32_t x[256];
    for (uint32_t i = 0; i < 256; ++i) x[i] = seed + i;
    for (uint32_t r = 0; r < rounds; ++r)
        for (uint32_t i = 0; i < 256; ++i) x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
    for (uint32_t i = 0; i < 256; ++i) out[i] = x[i];
}
