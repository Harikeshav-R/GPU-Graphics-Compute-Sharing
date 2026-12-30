#version 450

// Serial dependency chain run by the single covered fragment of a 1x1 framebuffer.
layout(push_constant) uniform Params {
    uint seed;
    uint rounds;
} params;

layout(set = 0, binding = 0, std430) writeonly buffer Result {
    uint value;
} result;

void main() {
    uint x = params.seed;
    for (uint i = 0u; i < params.rounds; ++i) {
        x ^= x >> 16;
        x = x * 1664525u + 1013904223u;
    }
    result.value = x;
}
