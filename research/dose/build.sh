#!/usr/bin/env bash
# Build E10 on the target: wide.ptx and ./host (timed), then probe.ptx and ./probe
# (placement diagnostic). Exit status reflects the timed build only; a failed diagnostic
# leaves no ./probe and explains itself in probe.build.log. Sources come from ../pressure
# (host.cpp through host.patch) and ../domain, whose staged SPIR-V the host loads.
set -euo pipefail
cd "$(dirname "$0")"
rm -f host probe host.gen.cpp probe_ptx.gen.cpp wide.ptx probe.ptx probe.cubin probe.sass

nvcc=$(command -v nvcc)
cuda_include=${CUDA_HOME:-${nvcc%/bin/nvcc}}/include
cxx=(g++ -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -isystem "$cuda_include"
    -I. -I../pressure)

"$nvcc" -arch=sm_80 -O2 -ptx ../domain/wide.cu -o wide.ptx
patch -s -F0 -o host.gen.cpp ../pressure/host.cpp host.patch
"${cxx[@]}" host.gen.cpp ../pressure/graphics.cpp ../pressure/ptx.cpp -o host -lvulkan -lcuda

# The recurrence's multiply-adds (not the IMAD.MOV constant loads) must lie between the first
# and last global timer read.
probe() {
    "$nvcc" -arch=sm_80 -O2 -I. -ptx probe.cu -o probe.ptx &&
        ptxas -arch=sm_80 probe.ptx -o probe.cubin &&
        cuobjdump -sass probe.cubin >probe.sass &&
        awk '{ line = tolower($0) }
             line ~ /sr_globaltimer/ { if (!first) first = NR; last = NR }
             line ~ /imad(\.u32)? +r[0-9].*0x3c6ef35f/ { if (!lo) lo = NR; hi = NR }
             END { if (first && lo && first < lo && hi < last) exit 0
                   print "probe.sass: recurrence not bracketed by timer reads"; exit 1 }' \
            probe.sass &&
        sed 's/wide\.ptx/probe.ptx/g' ../pressure/ptx.cpp >probe_ptx.gen.cpp &&
        "${cxx[@]}" -DE10_PROBE host.gen.cpp ../pressure/graphics.cpp probe_ptx.gen.cpp \
            -o probe -lvulkan -lcuda
}
if ! probe >probe.build.log 2>&1; then
    rm -f probe
    echo 'build.sh: probe build failed (diagnostic only)' >&2
    cat probe.build.log >&2
fi
