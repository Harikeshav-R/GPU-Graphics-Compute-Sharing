#!/usr/bin/env bash
# Build E11 on the target: base.ptx and ./host. The host source is ../domain/host.cpp through
# host.patch; the SPIR-V is the frozen ../domain pair, copied here unchanged (no shader tools
# on the target). ./host loads base.ptx and the SPIR-V from the working directory.
set -euo pipefail
cd "$(dirname "$0")"
rm -f host host.gen.cpp base.ptx base.vert.spv base.frag.spv

nvcc=$(command -v nvcc)
cuda_include=${CUDA_HOME:-${nvcc%/bin/nvcc}}/include

cp ../domain/base.vert.spv ../domain/base.frag.spv .
"$nvcc" -arch=sm_80 -O2 -ptx ../queue/kernel.cu -o base.ptx
patch -s -F0 -o host.gen.cpp ../domain/host.cpp host.patch
g++ -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -isystem "$cuda_include" \
    -I. -I../domain host.gen.cpp ../domain/graphics.cpp ../domain/ptx.cpp gl.cpp \
    -o host -lEGL -lOpenGL -lvulkan -lcuda
