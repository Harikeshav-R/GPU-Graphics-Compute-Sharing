#!/usr/bin/env bash
# Run inside one Slurm GPU step, from the directory containing both probes.
set -euo pipefail
fail() { echo "FAIL: $*" >&2; exit 1; }

slot=${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}
[[ $slot =~ ^[0-9]+$ ]] || fail 'expected a single Slurm GPU'
unset DISPLAY WAYLAND_DISPLAY
visible=${CUDA_VISIBLE_DEVICES:-}
[[ $visible =~ ^[0-9]+$ || $visible =~ ^GPU-[[:xdigit:]-]+$ ]] || fail 'expected a single CUDA visibility token'
printf 'Slurm GPU: %s; ' "$slot"
if [[ $visible == GPU-* ]]; then echo 'CUDA visibility: UUID'; else echo "CUDA visibility: $visible"; fi

# Preserve Slurm's visibility mask. Numeric step IDs, CUDA ordinals and NVML
# indices need not agree; identify the sole CUDA device before launching work.
uuid=$(./cuda-check --uuid)
if [[ $visible == GPU-* && $uuid != "$visible" ]]; then fail 'Slurm UUID mismatch'; fi
actual=$(nvidia-smi -i "$uuid" --query-gpu=uuid --format=csv,noheader)
[[ $actual == "$uuid" ]] || fail 'CUDA and NVML UUIDs differ'
echo 'PASS: sole CUDA device matched NVML by UUID'
nvidia-smi -i "$uuid" --query-gpu=name,pci.bus_id,driver_version,compute_mode,memory.total --format=csv
mig=$(nvidia-smi -i "$uuid" --query-gpu=mig.mode.current --format=csv,noheader)
echo "MIG: $mig"
[[ $mig == Disabled ]] || fail 'need a full, non-MIG A100'

./cuda-check "$uuid"
./egl "$uuid"
