// Record shared by the E10 probe kernel and its host (diagnostic only; never timed).
#pragma once

// The records follow the 1024 x 256 output words in the probe's enlarged ptx buffer, so the
// probe kernel keeps wide.cu's parameters.
constexpr unsigned int kProbeOffsetWords = 1024u * 256u;

// Written once per block by lane 0. The host fills the launched records with 0xFF bytes
// before each launch.
struct ProbeRecord {
    unsigned int sm0, sm1, bytes, pad;
    unsigned long long t0, t1;
};
static_assert(sizeof(ProbeRecord) == 32, "probe record layout");
