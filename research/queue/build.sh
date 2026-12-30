#!/usr/bin/env bash
# Build kernel.ptx and ./host on the target. SPIR-V is built separately.
set -euo pipefail
cd "$(dirname "$0")"

nvcc=$(command -v nvcc)
cuda_include=${CUDA_HOME:-${nvcc%/bin/nvcc}}/include

"$nvcc" -arch=sm_80 -O2 -ptx kernel.cu -o kernel.ptx
g++ -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -isystem "$cuda_include" \
    host.cpp graphics.cpp ptx.cpp -o host -lvulkan -lcuda
