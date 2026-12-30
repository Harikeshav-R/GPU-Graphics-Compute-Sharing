// Exact CPU replay of the E06-E08 CSV words for analyze.py, independent of the host oracle.
// stdin, one output vector per request: kind rounds side_seed lanes n word[0..n)
//   kind 0 (base):  word i = chain(seed + i), n = lanes
//   kind 1 (wide, heavy): word i = chain(seed + i) ^ i, n = lanes (the emitted prefix)
//   kind 2 (clock): [lanes final states][257 x (t_low, t_high, lane0 x before mix)]
// stdout: 1 if every word is exact, else 0. Recorded timestamps are inputs of the replay;
// their order is checked by the analysis.
#include <cinttypes>
#include <cstdio>
#include <vector>

namespace {

constexpr uint32_t kRecords = 257;
constexpr uint32_t kMaxLanes = 256;

void advance(uint32_t* x, uint32_t lanes, uint32_t rounds) {
    for (uint32_t r = 0; r < rounds; ++r)
        for (uint32_t i = 0; i < lanes; ++i) x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
}

bool verify(uint32_t kind, uint32_t rounds, uint32_t seed, uint32_t lanes,
            const std::vector<uint32_t>& word) {
    uint32_t x[kMaxLanes];
    for (uint32_t i = 0; i < lanes; ++i) x[i] = seed + i;
    if (kind == 2) {
        uint32_t length = 0;
        for (uint32_t r = 0; r < kRecords; ++r) {
            const uint32_t* record = word.data() + lanes + 3 * r;
            if (record[2] != x[0]) return false;
            if (r + 1 == kRecords) break;
            const uint32_t low = record[0];
            length = r % 2 == 0 ? 2048u + ((x[0] ^ low) & 4095u) : 8192u - length;
            for (uint32_t i = 0; i < lanes; ++i) x[i] ^= low;
            advance(x, lanes, length);
        }
    } else {
        advance(x, lanes, rounds);
    }
    for (uint32_t i = 0; i < lanes; ++i)
        if (word[i] != (kind == 1 ? x[i] ^ i : x[i])) return false;
    return true;
}

}  // namespace

int main() {
    uint32_t kind, rounds, seed, lanes, n;
    std::vector<uint32_t> word;
    int got;
    while ((got = std::scanf("%" SCNu32 " %" SCNu32 " %" SCNu32 " %" SCNu32 " %" SCNu32, &kind,
                             &rounds, &seed, &lanes, &n)) == 5) {
        if (kind > 2 || lanes == 0 || lanes > kMaxLanes ||
            n != lanes + (kind == 2 ? 3 * kRecords : 0))
            return 2;
        word.resize(n);
        for (uint32_t& w : word)
            if (std::scanf("%" SCNu32, &w) != 1) return 2;
        std::puts(verify(kind, rounds, seed, lanes, word) ? "1" : "0");
    }
    return got == EOF ? 0 : 2;
}
