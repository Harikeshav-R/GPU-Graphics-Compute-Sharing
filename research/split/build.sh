#!/usr/bin/env bash
# Build E12 on the target: base.ptx and ./host. graphics.cpp, ptx.cpp and gl.cpp are the
# frozen ../domain and ../bridge sources; ptx.cpp is also compiled a second time under other
# names, giving the second logical device its own module and device-level entry points. The
# SPIR-V is the frozen ../domain pair, copied unchanged. ./host loads base.ptx and the SPIR-V
# from the working directory.
set -euo pipefail
cd "$(dirname "$0")"
rm -f host base.ptx base.vert.spv base.frag.spv ptx_secondary.o

nvcc=$(command -v nvcc)
cuda_include=${CUDA_HOME:-${nvcc%/bin/nvcc}}/include
flags=(-O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -isystem "$cuda_include")

cp ../domain/base.vert.spv ../domain/base.frag.spv .
"$nvcc" -arch=sm_80 -O2 -ptx ../queue/kernel.cu -o base.ptx
g++ "${flags[@]}" -Dptx_init=ptx_secondary_init -Dptx_record=ptx_secondary_record \
    -Dptx_destroy=ptx_secondary_destroy -c ../domain/ptx.cpp -o ptx_secondary.o
g++ "${flags[@]}" host.cpp ../domain/graphics.cpp ../domain/ptx.cpp ptx_secondary.o \
    ../bridge/gl.cpp -o host -lEGL -lOpenGL -lvulkan -lcuda
rm ptx_secondary.o
