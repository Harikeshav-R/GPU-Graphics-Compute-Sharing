#include <stdint.h>
#include <stddef.h>
typedef uint32_t v4 __attribute__((vector_size(16)));
/* x[0..32) advanced n rounds in place; 8 independent NEON chains hide latency */
void replay32(uint32_t *x, uint64_t n) {
    v4 a[8];
    __builtin_memcpy(a, x, sizeof a);
    for (uint64_t i = 0; i < n; i++)
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
            a[k] ^= a[k] >> 16;
            a[k] = a[k] * 1664525u + 1013904223u;
        }
    __builtin_memcpy(x, a, sizeof a);
}
