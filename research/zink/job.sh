#!/usr/bin/env bash
# E13a wrapper, run from research/zink/ (or a staged copy of the research/ layout). Protocol:
# ../ZINK.md. Read-only discovery: nothing is built, installed, loaded or overridden. No
# account, user, host or job identifiers belong in this file. Steps, in order:
#   1. workstation   bash job.sh stage NEWDIR REV   copy exactly the needed files into NEWDIR,
#                    laid out as research/, with NEWDIR/base-revision and
#                    NEWDIR/manifest.sha256; transfer NEWDIR privately
#   2. login node    in NEWDIR/zink: ACCOUNT=... bash job.sh submit     once. No retries.
#                    Refuses a shell that carries GPU visibility or Slurm job variables, so
#                    the job's mask can only be the one Slurm sets, or LD_PRELOAD, LD_AUDIT
#                    or a BASH_ENV other than the site Lmod init. It marks the attempt
#                    (./submitted) before sbatch, so there is one even while queued.
#   3. workstation   fetch zink/job.log and zink/out/, then
#                    bash job.sh sanitize 'EXTRA_RE_OR_EMPTY' PATH/job.log PATH/out
#                    where EXTRA_RE lists the private account, user, host and job strings
set -euo pipefail
umask 077
fail() { echo "FAIL: $*" >&2; exit 1; }

# Everything the job reads or hashes, relative to research/.
STAGED=(ZINK.md zink/job.sh zink/run.py zink/device.py zink/libraries.py)

stage() {
    local dest=${1:?new staging directory} rev=${2:?base revision} name
    [[ ! -e $dest ]] || fail "$dest exists"
    rev=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --verify "$rev^{commit}") ||
        fail 'unknown base revision'
    mkdir -p "$dest/zink"
    dest=$(cd "$dest" && pwd)
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    for name in "${STAGED[@]}"; do
        cp "$name" "$dest/$name"
    done
    echo "$rev" >"$dest/base-revision"
    (cd "$dest" && sha256sum "${STAGED[@]}" base-revision >manifest.sha256)
    echo "staged ${#STAGED[@]} files, base-revision and manifest.sha256"
}

sanitize() {
    local extra=$1 found=0
    shift
    [[ $# -gt 0 ]] || fail 'name the evidence files to scan'
    local pattern='[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-|[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]|/users/|/home/|/Users/|/fs/|SLURM_JOB_ID|\.osc\.edu'
    grep -rnE "$pattern${extra:+|$extra}" "$@" || found=$?
    [[ $found == 1 ]] || fail 'identifiers remain (listed above) or the scan failed'
    echo 'sanitizer check: no identifier matches'
}

submit() {
    local name
    for name in CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL \
        "${!SLURM_JOB@}" "${!SLURM_STEP@}" "${!SLURM_GPUS@}"; do
        [[ -z ${!name+x} ]] || fail "submit from a clean shell: $name is set"
    done
    # sbatch exports this shell to the job: nothing may inject code into its processes.
    for name in LD_PRELOAD LD_AUDIT; do
        [[ -z ${!name:-} ]] || fail "submit from a clean shell: $name is set"
    done
    # OSC's default BASH_ENV is site-administered (not root-owned); accept that path only.
    [[ -z ${BASH_ENV:-} || ($BASH_ENV == /apps/lmod/lmod/init/bash && ! -w $BASH_ENV) ]] ||
        fail 'submit from a clean shell: BASH_ENV is not the unwritable site Lmod init'
    [[ -n ${ACCOUNT:-} ]] || fail 'set ACCOUNT to the approved project'
    [[ ! -e out && ! -e job.log ]] || fail 'already submitted; no retries'
    # Atomic and kept even if sbatch fails.
    (set -C; : >submitted) 2>/dev/null || fail 'already submitted; no retries'
    sbatch --account="$ACCOUNT" --partition=debug-nextgen --nodes=1 --ntasks=1 \
        --cpus-per-task=4 --gres=gpu:1 --time=00:05:00 --job-name=e13a --output=job.log \
        job.sh run
}

# Loader-relevant variables of this process: names and whether set, never values.
process_env() {
    local name
    for name in LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT LIBGL_DRIVERS_PATH LIBGL_ALWAYS_SOFTWARE \
        GBM_BACKENDS_PATH MESA_LOADER_DRIVER_OVERRIDE GALLIUM_DRIVER EGL_PLATFORM \
        __EGL_VENDOR_LIBRARY_FILENAMES __EGL_VENDOR_LIBRARY_DIRS VK_ICD_FILENAMES \
        VK_DRIVER_FILES BASH_ENV; do
        if [[ -z ${!name+x} ]]; then
            echo "env $name: unset"
        else
            echo "env $name: set"
        fi
    done
    case ${CUDA_DEVICE_ORDER-unset} in
        unset) echo 'env CUDA_DEVICE_ORDER: unset' ;;
        PCI_BUS_ID) echo 'env CUDA_DEVICE_ORDER: pci-bus-id' ;;
        FASTEST_FIRST) echo 'env CUDA_DEVICE_ORDER: fastest-first' ;;
        *) echo 'env CUDA_DEVICE_ORDER: other' ;;
    esac
}

run() {
    [[ -n ${SLURM_JOB_ID:-} ]] || fail 'not inside a Slurm allocation'
    cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the staged zink directory}"
    [[ ${SLURM_JOB_GPUS:-} =~ ^[0-9]+$ ]] || fail 'need exactly one allocated GPU'
    [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[0-9a-f-]+)$ ]] || fail 'need one CUDA visibility token'
    [[ ! -e out ]] || fail 'out exists; no retries'
    (cd .. && sha256sum -c --quiet manifest.sha256) ||
        fail 'staged files differ from the pre-submission record'

    date -u +%FT%TZ
    echo 'study: e13a'
    echo "base revision: $(cat ../base-revision)"
    cat ../manifest.sha256
    uname -sr
    grep PRETTY_NAME /etc/os-release || true
    /usr/bin/python3 -V
    env -i PATH=/usr/bin:/bin LC_ALL=C timeout -k 2s 10s rpm -q mesa-libEGL mesa-dri-drivers \
        mesa-libgbm libglvnd-egl libglvnd-opengl vulkan-loader || true
    # Site device confinement, as configured; context only, not a proof of isolation.
    grep -E '^ *ConstrainDevices *=' /etc/slurm/cgroup.conf 2>/dev/null ||
        echo 'ConstrainDevices: not readable here'
    process_env

    # run.py is silent by design; stray output may hold paths, so only its size is kept.
    local status=0 stray
    stray=$(timeout -k 5s 110s /usr/bin/python3 -E -s -B run.py out 2>&1 | wc -c) || status=$?
    echo "run.py exit: $status"
    echo "run.py stray output bytes (withheld): $((stray))"
    if [[ $status == 0 && -f out/result.json ]]; then
        cat out/result.json
        sha256sum out/result.json
    else
        echo 'no result: E13a decision is inconclusive'
    fi
    date -u +%FT%TZ
    exit "$status"
}

case ${1:-} in
    stage) stage "${2:-}" "${3:-}" ;;
    sanitize) shift; sanitize "$@" ;;
    submit) submit ;;
    run) run ;;
    *) fail 'usage: job.sh stage NEWDIR REV | submit | run | sanitize EXTRA_RE PATH...' ;;
esac
