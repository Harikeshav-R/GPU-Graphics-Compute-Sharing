#version 450

// One independent E04 chain per fragment of a 256x256 R32_UINT attachment.
layout(push_constant) uniform Params {
    uint seed;
    uint rounds;
} params;

layout(location = 0) out uint value;

void main() {
    const uvec2 p = uvec2(gl_FragCoord.xy);
    const uint index = p.y * 256u + p.x;
    uint x = params.seed + (index & 255u);
    for (uint i = 0u; i < params.rounds; ++i) {
        x ^= x >> 16;
        x = x * 1664525u + 1013904223u;
    }
    value = x ^ index;
}
