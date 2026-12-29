#!/usr/bin/env bash
# A04: run from the staged build directory in the approved one-GPU nsight job.
set -euo pipefail
umask 077
unset DISPLAY WAYLAND_DISPLAY
bash run.sh
uuid=$(./cuda-check --uuid)
work=$(mktemp -d "${TMPDIR:-/tmp}/a04.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" HOME="$work"
nsys --version

# First establish GL timestamps independently of profiler interception.
status=0
for size in short long; do
    echo "--- standalone $size timer ---"
    timeout 45s ./timed "$uuid" "$size" timer || status=1
done

# Collect each combination separately. Missing workload tables are findings,
# not a reason to skip the other captures or substitute CPU API intervals.
for mode in plain timer; do
    for size in short long; do
        echo "--- traced $size $mode ---"
        base="$work/$size-$mode"
        rc=0
        timeout 60s nsys profile --sample=none --cpuctxsw=none --trace=opengl \
            --opengl-gpu-workload=true --export=sqlite --output="$base" \
            ./timed "$uuid" "$size" "$mode" || rc=$?
        echo "nsys exit: $rc"
        if ((rc != 0)); then status=1; fi
        if [[ ! -s $base.sqlite ]]; then
            echo 'No SQLite export'
            status=1
            continue
        fi
        python3 trace_summary.py "$base.sqlite" || status=1
    done
done
exit "$status"
