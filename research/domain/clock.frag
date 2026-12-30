#version 450
#extension GL_EXT_shader_realtime_clock : require

// E04 chain cut into 256 timestamped segments by the single fragment of a 1x1
// framebuffer. Device-clock bits feed both the state and the segment lengths, so
// the timestamps cannot be folded away; each even/odd pair runs exactly 8192
// steps, 1048576 in total. params.rounds is unused (same push layout as base).
layout(push_constant) uniform Params {
    uint seed;
    uint rounds;
} params;

// words[0] = final state; then {t_low, t_high, x_before_mix} for i = 0..256.
layout(set = 0, binding = 0, std430) writeonly buffer Result {
    uint words[];
} result;

void record(uint i, uvec2 t, uint x) {
    result.words[1u + 3u * i] = t.x;
    result.words[2u + 3u * i] = t.y;
    result.words[3u + 3u * i] = x;
}

void main() {
    uint x = params.seed;
    uint len = 0u;
    for (uint i = 0u; i < 256u; ++i) {
        const uvec2 t = clockRealtime2x32EXT();
        record(i, t, x);
        len = (i & 1u) == 0u ? 2048u + ((x ^ t.x) & 4095u) : 8192u - len;
        x ^= t.x;
        for (uint r = 0u; r < len; ++r) {
            x ^= x >> 16;
            x = x * 1664525u + 1013904223u;
        }
    }
    record(256u, clockRealtime2x32EXT(), x);
    result.words[0] = x;
}
