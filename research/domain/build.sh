#!/usr/bin/env bash
# Build {base,clock,wide}.ptx and ./host on the target. SPIR-V is built separately
# (build_shaders.sh) and staged. base.ptx is the frozen queue kernel.
set -euo pipefail
cd "$(dirname "$0")"

nvcc=$(command -v nvcc)
cuda_include=${CUDA_HOME:-${nvcc%/bin/nvcc}}/include

for kernel in base:../queue/kernel.cu clock:clock.cu wide:wide.cu; do
    "$nvcc" -arch=sm_80 -O2 -ptx "${kernel#*:}" -o "${kernel%%:*}.ptx"
done
g++ -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -isystem "$cuda_include" \
    host.cpp graphics.cpp ptx.cpp -o host -lvulkan -lcuda
