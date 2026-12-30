// CPU reference for one side's output, run after the timed interval.
#pragma once

#include "common.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// Written to every output word before a row. The check fails closed: a word whose expected
// value equals this poison (or, in wide/heavy, the raster clear ~seed) never counts, because
// it could not be told from an unwritten one; such a row is rejected even if it ran correctly.
constexpr uint32_t kPoison = 0xA5A5A5A5u;

constexpr uint32_t kClockRecords = 257;  // one per burst boundary: 256 mixes and the final state

template <size_t N>
inline void advance(uint32_t (&x)[N], uint32_t lanes, uint32_t rounds) {
    for (uint32_t r = 0; r < rounds; ++r)
        for (uint32_t i = 0; i < lanes; ++i) x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
}

// Words are [final lane states][kClockRecords x (t_low, t_high, lane0 x before mix)].
// Timestamps are device inputs: they are replayed, and count as correct when the state
// recorded beside them is, neither half is poison and the 64-bit time exceeds the previous
// record's. A wrong or unwritten t_low changes every later state.
inline uint32_t check_clock(uint32_t seed, const std::vector<uint32_t>& actual) {
    const uint32_t lanes = static_cast<uint32_t>(actual.size()) - 3 * kClockRecords;
    uint32_t x[32] = {};
    for (uint32_t i = 0; i < lanes; ++i) x[i] = seed + i;
    uint32_t correct = 0, burst = 0;
    uint64_t previous = 0;
    for (uint32_t r = 0; r < kClockRecords; ++r) {
        const uint32_t* record = actual.data() + lanes + 3 * r;
        const uint32_t t_low = record[0], t_high = record[1];
        const uint64_t time = uint64_t{t_high} << 32 | t_low;
        if (record[2] == x[0] && x[0] != kPoison) {
            const bool stamped = t_low != kPoison && t_high != kPoison && time > previous;
            correct += stamped ? 3 : 1;
        }
        previous = time;
        if (r + 1 == kClockRecords) break;
        // Bursts come in pairs of 8192 rounds: 128 pairs are 1048576 rounds exactly.
        burst = r % 2 == 0 ? 2048 + ((x[0] ^ t_low) & 4095) : 8192 - burst;
        for (uint32_t i = 0; i < lanes; ++i) x[i] ^= t_low;
        advance(x, lanes, burst);
    }
    for (uint32_t i = 0; i < lanes; ++i) correct += actual[i] == x[i] && x[i] != kPoison;
    return correct;
}

// Returns how many of the actual words agree with the reference for this side seed.
inline uint32_t check_output(uint32_t seed, uint32_t rounds, const std::vector<uint32_t>& actual) {
    const uint32_t size = static_cast<uint32_t>(actual.size());
    uint32_t correct = 0;
    switch (mode) {
        case Mode::clock:
            return check_clock(seed, actual);
        case Mode::base: {  // 1 or 32 lanes, one chain each
            uint32_t x[32] = {};
            for (uint32_t i = 0; i < size; ++i) x[i] = seed + i;
            advance(x, size, rounds);
            for (uint32_t i = 0; i < size; ++i) correct += actual[i] == x[i] && x[i] != kPoison;
            return correct;
        }
        case Mode::wide:
        case Mode::heavy: {  // word i is chain(seed + (i & 255)) ^ i
            uint32_t x[256];
            for (uint32_t i = 0; i < 256; ++i) x[i] = seed + i;
            advance(x, 256, rounds);
            for (uint32_t i = 0; i < size; ++i) {
                const uint32_t expected = x[i & 255] ^ i;
                correct += actual[i] == expected && expected != kPoison && expected != ~seed;
            }
            return correct;
        }
    }
    return 0;
}
