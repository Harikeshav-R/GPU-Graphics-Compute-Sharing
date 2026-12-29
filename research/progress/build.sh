#!/usr/bin/env bash
# Run in progress/ in a fresh private staging tree on Ascend.
set -euo pipefail
cd ../baseline
module load cuda/12.6.2
nvcc --version
g++ --version
bash build.sh
nvcc -std=c++17 -arch=sm_80 -O2 -Xcompiler=-Wall,-Wextra ../progress/probe.cu -o probe
cuobjdump -sass probe > probe.sass
# Only the driver API probe needs newer headers; do not load a new runtime.
module swap cuda/12.6.2 cuda/12.9.1
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
g++ -std=c++17 -O2 -Wall -Wextra -I. -I"$cuda/include" ../progress/capabilities.cpp \
    -L"$cuda/lib64/stubs" -lcuda -lvulkan -lEGL -lOpenGL -o capabilities
sha256sum probe probe.sass capabilities
