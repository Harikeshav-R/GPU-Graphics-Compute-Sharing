#!/usr/bin/env bash
# Build wide.ptx and ./host on the target. SPIR-V is the staged ../domain build.
set -euo pipefail
cd "$(dirname "$0")"

nvcc=$(command -v nvcc)
cuda_include=${CUDA_HOME:-${nvcc%/bin/nvcc}}/include

"$nvcc" -arch=sm_80 -O2 -ptx ../domain/wide.cu -o wide.ptx
g++ -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -isystem "$cuda_include" \
    host.cpp graphics.cpp ptx.cpp -o host -lvulkan -lcuda
