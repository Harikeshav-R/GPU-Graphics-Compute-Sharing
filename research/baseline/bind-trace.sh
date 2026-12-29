#!/usr/bin/env bash
# E01b diagnostic only: same workers and frozen long setting as the first run.
set -euo pipefail
umask 077
unset DISPLAY WAYLAND_DISPLAY CUDA_LAUNCH_BLOCKING
timeout -k 5s 20s bash ../preflight/run.sh
uuid=$(timeout -k 5s 10s ./cuda-check --uuid)
work=$(mktemp -d "${TMPDIR:-/tmp}/pair.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" HOME="$work"
nsys --version
for arm in gc cg async; do
    echo "--- trace $arm ---"
    base="$work/$arm"
    timeout -k 5s 75s nsys profile --sample=none --cpuctxsw=none --trace=cuda,opengl \
        --opengl-gpu-workload=true --export=sqlite --output="$base" \
        python3 pair.py trace "$uuid" 49300 8089 "$arm"
    python3 screen.py "$base.sqlite" | grep -E '^(gl_range,clean|total,measured),' | sed 's/^/strict,/'
    python3 bind_screen.py "$base.sqlite"
done
