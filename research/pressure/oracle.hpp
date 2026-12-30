// CPU reference for one side's output, run after the timed interval.
#pragma once

#include <cstddef>
#include <cstdint>

// Written to every active output word before a row. The check fails closed: a word whose
// expected value equals this poison (or, for gfx, the raster clear ~seed) never counts,
// because it could not be told from an unwritten one.
constexpr uint32_t kPoison = 0xA5A5A5A5u;

constexpr uint32_t kLanes = 256;  // distinct chains: gfx x coordinate, ptx thread in block

// Final state of the kLanes chains; the lane loop is inner so it vectorizes.
inline void chains(uint32_t seed, uint32_t rounds, uint32_t (&x)[kLanes]) {
    for (uint32_t i = 0; i < kLanes; ++i) x[i] = seed + i;
    for (uint32_t r = 0; r < rounds; ++r)
        for (uint32_t i = 0; i < kLanes; ++i)
            x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
}

// Correct words of a width x width gfx readback: word y*width+x holds the fragment with
// shader index y*256+x.
inline uint32_t check_gfx(uint32_t seed, uint32_t rounds, uint32_t width, const uint32_t* actual) {
    uint32_t x[kLanes];
    chains(seed, rounds, x);
    uint32_t correct = 0;
    for (uint32_t y = 0; y < width; ++y, actual += width)
        for (uint32_t i = 0; i < width; ++i) {
            const uint32_t expected = x[i] ^ (y * kLanes + i);
            correct += actual[i] == expected && expected != kPoison && expected != ~seed;
        }
    return correct;
}

// Correct words of a ptx output: word i is chain(seed + (i & 255)) ^ i.
inline uint32_t check_ptx(uint32_t seed, uint32_t rounds, uint32_t words, const uint32_t* actual) {
    uint32_t x[kLanes];
    chains(seed, rounds, x);
    uint32_t correct = 0;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t expected = x[i & (kLanes - 1)] ^ i;
        correct += actual[i] == expected && expected != kPoison;
    }
    return correct;
}
