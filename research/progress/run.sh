#!/usr/bin/env bash
# One unprofiled Slurm task; operate on private staged copies only.
set -euo pipefail
umask 077
cd ../baseline
unset DISPLAY WAYLAND_DISPLAY CUDA_LAUNCH_BLOCKING
date -u +%FT%TZ
uname -smr
python3 -V
timeout -k 5s 20s bash ../preflight/run.sh
uuid=$(timeout -k 5s 10s ./cuda-check --uuid)
timeout -k 5s 20s ./capabilities "$uuid"
PYTHONPATH=. timeout -k 5s 210s python3 -B ../progress/run.py "$uuid"
sha256sum samples.csv.gz
date -u +%FT%TZ
