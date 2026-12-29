#!/usr/bin/env bash
# Ascend login node with cuda/12.6.2 loaded. Run in baseline/ beside preflight/.
set -euo pipefail
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
cxx=(g++ -std=c++17 -Wall -Wextra -I"$cuda/include")
libs=(-L"$cuda/lib64/stubs" -lcuda -lEGL -lOpenGL)
nvcc -std=c++17 -arch=sm_80 ../preflight/cuda.cu -o cuda-check
"${cxx[@]}" ../preflight/egl.cpp "${libs[@]}" -o egl
# Keep the hashed A02 artifact intact. Reuse its identity code but leave stdout
# exclusively for the worker protocol.
awk '/^\/\/ Draws one flat triangle/{found=1; exit} {print} END{if(!found)exit 1; print "}"}' ../preflight/egl.cpp |
    sed -E 's/std::printf\(/std::fprintf(stderr, /g; s/std::puts\(("[^"]*")\)/std::fprintf(stderr, "%s\\n", \1)/g' > identity.inc
"${cxx[@]}" -O2 gl.cpp "${libs[@]}" -o gl
nvcc -std=c++17 -arch=sm_80 -O2 compute.cu -o compute
sha256sum identity.inc gl compute
