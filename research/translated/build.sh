#!/usr/bin/env bash
# Build ./probe on the OSC login node; needs no GPU. Loads cuda/12.6.2 in this process only.
# ./probe runs without LD_LIBRARY_PATH: system g++/libstdc++, the driver's libcuda (the stub is
# link-time only) and no run path baked into the binary.
type module >/dev/null 2>&1 || . /apps/lmod/lmod/init/bash
module load cuda/12.6.2 || exit 1

set -euo pipefail
cd "$(dirname "$0")"
rm -f probe
unset LD_RUN_PATH

cuda=${CUDA_HOME:?cuda module did not set CUDA_HOME}
/usr/bin/g++ -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers \
    -isystem "$cuda/include" guard.cpp render.cpp -o probe \
    -L"$cuda/lib64/stubs" -lcuda -lEGL -lOpenGL -lvulkan
