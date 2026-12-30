#include <stdint.h>

static inline uint32_t step(uint32_t x) {
    x ^= x >> 16;
    return x * 1664525u + 1013904223u;
}

/* out[i] = step^rounds(s + i), i < 256; lanes advance together so the loop vectorizes. */
void chain256(uint32_t s, uint32_t rounds, uint32_t *out) {
    uint32_t x[256];
    for (int i = 0; i < 256; ++i) x[i] = s + (uint32_t)i;
    for (uint32_t r = 0; r < rounds; ++r)
        for (int i = 0; i < 256; ++i) x[i] = step(x[i]);
    for (int i = 0; i < 256; ++i) out[i] = x[i];
}

/* Replays one side from its recorded t_low. Lane 0 supplies L_i for all lanes. */
void clock_replay(uint32_t s, const uint32_t tlow[257], uint32_t before[257],
                  uint32_t len[256], uint32_t final_lanes[32]) {
    uint32_t x[32];
    for (int l = 0; l < 32; ++l) x[l] = s + (uint32_t)l;
    for (int i = 0; i < 257; ++i) {
        before[i] = x[0];
        if (i == 256) break;
        uint32_t n = (i & 1) ? 8192u - len[i - 1] : 2048u + ((x[0] ^ tlow[i]) & 4095u);
        len[i] = n;
        for (int l = 0; l < 32; ++l) x[l] ^= tlow[i];
        for (uint32_t r = 0; r < n; ++r)
            for (int l = 0; l < 32; ++l) x[l] = step(x[l]);
    }
    for (int l = 0; l < 32; ++l) final_lanes[l] = x[l];
}
