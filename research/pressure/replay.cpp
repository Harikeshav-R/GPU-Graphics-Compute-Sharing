// Exact CPU replay of the E09 CSV words for analyze.py, independent of the host oracle.
// stdin, one retained vector per request: side rounds side_seed width word[0..256)
//   side 0 (gfx): word y*width+x = chain(side_seed + x) ^ (y*256 + x)
//   side 1 (ptx): word i         = chain(side_seed + (i & 255)) ^ i      (width ignored)
// stdout: 1 if every word is exact, else 0. The 256 chain states repeat for every request
// with the same (rounds, side_seed), so each set is advanced once and cached.
#include <array>
#include <cinttypes>
#include <cstdio>
#include <unordered_map>

namespace {

constexpr uint32_t kLanes = 256;

using Lanes = std::array<uint32_t, kLanes>;

Lanes advance(uint32_t seed, uint32_t rounds) {
    Lanes x;
    for (uint32_t i = 0; i < kLanes; ++i) x[i] = seed + i;
    for (uint32_t r = 0; r < rounds; ++r)  // fixed-count inner loop, vectorized
        for (uint32_t i = 0; i < kLanes; ++i) x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
    return x;
}

}  // namespace

int main() {
    std::unordered_map<uint64_t, Lanes> cache;
    uint32_t side, rounds, seed, width;
    int got;
    while ((got = std::scanf("%" SCNu32 " %" SCNu32 " %" SCNu32 " %" SCNu32, &side, &rounds, &seed,
                             &width)) == 4) {
        if (side > 1 || width == 0 || width > kLanes) return 2;
        const auto found = cache.try_emplace(uint64_t{rounds} << 32 | seed);
        Lanes& x = found.first->second;
        if (found.second) x = advance(seed, rounds);
        bool exact = true;
        for (uint32_t i = 0; i < kLanes; ++i) {
            uint32_t word;
            if (std::scanf("%" SCNu32, &word) != 1) return 2;
            exact &= word == (side == 0 ? x[i % width] ^ (i / width * kLanes + i % width)
                                        : x[i] ^ i);
        }
        std::puts(exact ? "1" : "0");
    }
    return got == EOF ? 0 : 2;
}
