#!/usr/bin/env bash
# One Ascend step with --gres=gpu:1,nsight. Run from the private build directory.
set -euo pipefail
umask 077
unset DISPLAY WAYLAND_DISPLAY CUDA_LAUNCH_BLOCKING
timeout -k 5s 20s bash ../preflight/run.sh
uuid=$(timeout -k 5s 10s ./cuda-check --uuid)
work=$(mktemp -d "${TMPDIR:-/tmp}/pair.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" HOME="$work"
nsys --version
rounds=$(timeout -k 5s 45s python3 pair.py pilot "$uuid")
[[ $rounds =~ ^[0-9]+\ [0-9]+$ ]]
read -r gl cuda <<< "$rounds"
echo "frozen GL=$gl CUDA=$cuda"
echo 'restart,setting,arm,batch,first,host_ns,gl_ns,cuda_ns' > batches.csv
timeout -k 5s 210s python3 pair.py study "$uuid" "$gl" "$cuda" >> batches.csv
wc -l batches.csv

# Diagnostic trace per arm, separate from the five matched timing restarts.
status=0
for arm in gc cg async; do
    echo "--- trace $arm ---"
    base="$work/$arm"
    if timeout -k 5s 75s nsys profile --sample=none --cpuctxsw=none --trace=cuda,opengl \
        --opengl-gpu-workload=true --export=sqlite --output="$base" \
        python3 pair.py trace "$uuid" "$gl" "$cuda" "$arm"; then
        python3 screen.py "$base.sqlite" || status=1
    else
        echo "Capture failed: $arm"
        status=1
    fi
done
exit "$status"
