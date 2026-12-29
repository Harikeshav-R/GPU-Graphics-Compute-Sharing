#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr unsigned slots = 8;
constexpr unsigned side = 256;

[[noreturn]] inline void workerFail(const char* reason) {
    std::fprintf(stderr, "FAIL: %s\n", reason);
    std::exit(1);
}

// Independent CPU oracle: compose the affine map by binary powering, not
// the GPU's per-element loop. Unsigned arithmetic is modulo 2^32.
struct Oracle {
    uint32_t multiplier = 1, offset = 0;

    explicit Oracle(uint32_t rounds) {
        uint32_t a = 1664525u, b = 1013904223u;
        while (rounds) {
            if (rounds & 1u) {
                multiplier *= a;
                offset = a * offset + b;
            }
            b *= a + 1u;
            a *= a;
            rounds >>= 1;
        }
    }

    bool matches(const std::vector<uint32_t>& words, uint32_t frame, uint32_t tag) const {
        const uint32_t salt = (frame * 0x9e3779b9u) ^ tag;
        for (uint32_t i = 0; i < words.size(); ++i)
            if (words[i] != (i ^ salt) * multiplier + offset) return false;
        return true;
    }
};

// Parent sends one command per phase: prepare, release, then (only after
// every active worker has finished on device) deferred readback/validation.
template<class Worker>
int serve(int argc, char** argv) {
    if (argc != 2) workerFail("expected device UUID");
    Worker worker(argv[1]);
    std::vector<uint32_t> words(Worker::elements);
    std::puts("READY");
    std::fflush(stdout);
    uint32_t first, rounds, shortMode;
    while (std::scanf("%u%u%u", &first, &rounds, &shortMode) == 3) {
        const Oracle expected(rounds);
        std::puts("ARMED");
        std::fflush(stdout);
        char command;
        if (std::scanf(" %c", &command) != 1 || command != 'G') workerFail("missing release");
        const uint64_t ns = worker.run(first, rounds, shortMode != 0);
        if (!ns) workerFail("empty device interval");
        std::printf("DONE %llu\n", static_cast<unsigned long long>(ns));
        std::fflush(stdout);
        if (std::scanf(" %c", &command) != 1 || command != 'V') workerFail("missing verify");
        for (unsigned slot = 0; slot < slots; ++slot) {
            worker.read(slot, words.data());
            if (slot < 2 && expected.matches(words, first + 1 - slot, Worker::tag))
                workerFail("swapped frame accepted");
            if (!expected.matches(words, first + slot, Worker::tag)) {
                std::fprintf(stderr, "Mismatch frame=%u slot=%u rounds=%u\n", first + slot, slot, rounds);
                workerFail("incorrect output");
            }
        }
        std::puts("VERIFIED");
        std::fflush(stdout);
    }
    return std::feof(stdin) ? 0 : 1;
}
