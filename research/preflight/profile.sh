#!/usr/bin/env bash
# A03: one authorized Slurm step with --gres=gpu:1,nsight. Run from the A02 build directory.
set -euo pipefail
umask 077
unset DISPLAY WAYLAND_DISPLAY
bash run.sh
uuid=$(./cuda-check --uuid)
work=$(mktemp -d "${TMPDIR:-/tmp}/a03.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" HOME="$work"
nsys --version
ncu --version

# Keep each capability independent: a denied counter must not hide a working trace.
status=0
trace() {
    local label=$1 rc=0
    shift
    echo "--- $label ---"
    timeout 75s nsys profile --sample=none --cpuctxsw=none --export=sqlite \
        --output="$work/$label" "$@" || rc=$?
    echo "nsys exit: $rc"
    if [[ -s $work/$label.sqlite ]]; then
        python3 trace_summary.py "$work/$label.sqlite" || status=1
    else
        echo 'No SQLite export'
        status=1
    fi
    if ((rc != 0)); then status=1; fi
}

trace cuda --trace=cuda ./cuda-check "$uuid"
trace egl --trace=opengl --opengl-gpu-workload=true ./egl "$uuid"
# No --gpuctxsw: it cannot be scoped to this job on a shared node.
trace arrays --trace=opengl --opengl-gpu-workload=true ./arrays "$uuid"
trace metrics --trace=cuda --gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=1000 \
    ./cuda-check "$uuid"

echo '--- CUDA-only kernel counter ---'
timeout 75s ncu --config-file 0 --target-processes application-only --clock-control none --cache-control none \
    --kernel-name affine --launch-count 1 --metrics sm__cycles_elapsed.max ./cuda-check "$uuid" || status=1
exit "$status"
