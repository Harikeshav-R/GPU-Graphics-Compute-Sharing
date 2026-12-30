// CPU oracle for analyze.py, independent of the host's check.
// stdin: "rounds x0" pairs; stdout: the final word of each, in input order.
#include <cinttypes>
#include <cstdio>

namespace {

constexpr unsigned kWidth = 64;  // lanes advanced together so the loop vectorizes

void flush(uint32_t (&x)[kWidth], unsigned count, uint32_t rounds) {
    for (uint32_t r = 0; r < rounds; ++r)
        for (unsigned i = 0; i < kWidth; ++i)
            x[i] = (x[i] ^ (x[i] >> 16)) * 1664525u + 1013904223u;
    for (unsigned i = 0; i < count; ++i)
        std::printf("%" PRIu32 "\n", x[i]);
}

}  // namespace

int main() {
    uint32_t x[kWidth] = {};
    uint32_t rounds = 0, next_rounds, x0;
    unsigned count = 0;
    while (std::scanf("%" SCNu32 " %" SCNu32, &next_rounds, &x0) == 2) {
        if (count && (next_rounds != rounds || count == kWidth)) {
            flush(x, count, rounds);
            count = 0;
        }
        rounds = next_rounds;
        x[count++] = x0;
    }
    if (count)
        flush(x, count, rounds);
}
