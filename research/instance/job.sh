#!/usr/bin/env bash
# E14 wrapper, run from research/instance/ (or a staged copy of the research/ layout).
# Protocol: ../INSTANCE.md. No account, user, host or job identifiers belong in this file.
# Steps, in order:
#   1. workstation   bash job.sh stage NEWDIR REV   copy exactly the needed files into NEWDIR,
#                    laid out as research/, with NEWDIR/base-revision and
#                    NEWDIR/manifest.sha256; transfer NEWDIR privately
#   2. login node    in NEWDIR/instance: ACCOUNT=... bash job.sh submit     once. No retries.
#                    Needs the login shell's own LD_LIBRARY_PATH; refuses GPU visibility,
#                    Slurm job, preload and graphics-loader variables; builds ./probe (no
#                    GPU), records its hash, then marks the attempt (./submitted) before
#                    sbatch. A failed build does not spend the attempt. build.log and every
#                    private.* file stay private.
#   3. workstation   fetch instance/job.log and instance/out/ (nothing else), then
#                    bash job.sh sanitize 'EXTRA_RE_OR_EMPTY' PATH/job.log PATH/out
#                    where EXTRA_RE lists the private account, user, host and job strings
set -euo pipefail
umask 077
fail() { echo "FAIL: $*" >&2; exit 1; }

# Everything the job reads or hashes, relative to research/.
STAGED=(INSTANCE.md instance/job.sh instance/run.py instance/assess.py instance/build.sh
    instance/probe.cpp
    translated/run.py translated/data/e13r-attempt1/manifest.sha256
    ZINK.md zink/job.sh zink/run.py zink/device.py zink/libraries.py
    zink/data/e13a-attempt1/manifest.sha256)

stage() {
    local dest=${1:?new staging directory} rev=${2:?base revision} name
    [[ ! -e $dest ]] || fail "$dest exists"
    rev=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --verify "$rev^{commit}") ||
        fail 'unknown base revision'
    mkdir -p "$dest"
    dest=$(cd "$dest" && pwd)
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    for name in "${STAGED[@]}"; do
        mkdir -p "$dest/$(dirname "$name")"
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
    local pattern='[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-|[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]|/users/|/home/|/Users/|/fs/|/dev/dri/|SLURM_JOB_ID|\.osc\.edu'
    grep -rnE "$pattern${extra:+|$extra}" "$@" || found=$?
    [[ $found == 1 ]] || fail 'identifiers remain (listed above) or the scan failed'
    echo 'sanitizer check: no identifier matches'
}

# The staged files, and the frozen E13a and E13r files against what was recorded then.
verify_inputs() {
    (cd .. && sha256sum -c --quiet manifest.sha256) ||
        fail 'staged files differ from the pre-submission record'
    (cd .. && grep -v '  base-revision$' zink/data/e13a-attempt1/manifest.sha256 |
        sha256sum -c --quiet -) || fail 'E13a files differ from attempt 1'
    (cd .. && grep '  translated/run.py$' translated/data/e13r-attempt1/manifest.sha256 |
        sha256sum -c --quiet -) || fail 'E13r harness differs from attempt 1'
}

submit() {
    local name
    for name in CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL \
        "${!SLURM_JOB@}" "${!SLURM_STEP@}" "${!SLURM_GPUS@}"; do
        [[ -z ${!name+x} ]] || fail "submit from a clean shell: $name is set"
    done
    # sbatch exports this shell to the job; the same names stop the matrix there (run.py).
    for name in LD_PRELOAD LD_AUDIT "${!VK_@}" "${!__VK_@}" "${!__EGL_@}" "${!__GLX_@}" \
        "${!__NV_@}" "${!EGL_@}" "${!MESA_@}" "${!GALLIUM_@}" "${!LIBGL_@}" "${!GBM_@}" \
        "${!ZINK_@}" "${!DRI_@}"; do
        [[ -z ${!name+x} ]] || fail "submit from a clean shell: $name is set"
    done
    # The L=1 arms use the login shell's value, unmodified; without one they are meaningless.
    [[ -n ${LD_LIBRARY_PATH:-} ]] || fail 'LD_LIBRARY_PATH is empty; submit from the login shell'
    # OSC's default BASH_ENV is site-administered (not root-owned); accept that path only.
    [[ -z ${BASH_ENV:-} || ($BASH_ENV == /apps/lmod/lmod/init/bash && ! -w $BASH_ENV) ]] ||
        fail 'submit from a clean shell: BASH_ENV is not the unwritable site Lmod init'
    [[ -n ${ACCOUNT:-} ]] || fail 'set ACCOUNT to the approved project'
    [[ ! -e out && ! -e job.log && ! -e submitted ]] || fail 'already submitted; no retries'
    verify_inputs

    bash build.sh >build.log 2>&1 || fail 'build failed (see build.log); attempt not spent'
    [[ -x probe ]] || fail 'build produced no ./probe; attempt not spent'
    sha256sum probe >probe.sha256

    # Atomic and kept even if sbatch fails.
    (set -C; : >submitted) 2>/dev/null || fail 'already submitted; no retries'
    sbatch --account="$ACCOUNT" --partition=debug-nextgen --nodes=1 --ntasks=1 \
        --cpus-per-task=4 --gres=gpu:1 --time=00:05:00 --job-name=e14 --output=job.log \
        job.sh run
}

# Loader-relevant variables of this process: names and whether set, never values.
process_env() {
    local name
    for name in LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT LIBGL_DRIVERS_PATH LIBGL_ALWAYS_SOFTWARE \
        GBM_BACKENDS_PATH MESA_LOADER_DRIVER_OVERRIDE GALLIUM_DRIVER EGL_PLATFORM \
        __EGL_VENDOR_LIBRARY_FILENAMES __EGL_VENDOR_LIBRARY_DIRS VK_ICD_FILENAMES \
        VK_DRIVER_FILES VK_INSTANCE_LAYERS VK_LAYER_PATH VK_LOADER_DEBUG DISPLAY \
        WAYLAND_DISPLAY BASH_ENV; do
        if [[ -z ${!name+x} ]]; then
            echo "env $name: unset"
        else
            echo "env $name: set"
        fi
    done
}

run() {
    [[ -n ${SLURM_JOB_ID:-} ]] || fail 'not inside a Slurm allocation'
    cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the staged instance directory}"
    [[ ${SLURM_JOB_GPUS:-} =~ ^[0-9]+$ ]] || fail 'need exactly one allocated GPU'
    [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[0-9a-f-]+)$ ]] || fail 'need one CUDA visibility token'
    [[ ! -e out ]] || fail 'out exists; no retries'
    verify_inputs
    sha256sum -c --quiet probe.sha256 || fail 'probe differs from the login build'

    date -u +%FT%TZ
    echo 'study: e14'
    echo "base revision: $(cat ../base-revision)"
    cat ../manifest.sha256 probe.sha256
    uname -sr
    grep PRETTY_NAME /etc/os-release || true
    /usr/bin/python3 -V
    env -i PATH=/usr/bin:/bin LC_ALL=C timeout -k 2s 10s rpm -q gcc-c++ mesa-libEGL \
        mesa-dri-drivers mesa-libgbm libglvnd-egl libglvnd-opengl vulkan-loader || true
    grep -E '^ *ConstrainDevices *=' /etc/slurm/cgroup.conf 2>/dev/null ||
        echo 'ConstrainDevices: not readable here'
    process_env

    # run.py is silent by design; stray output may hold paths, so only its size is kept.
    # The loader reads LD_LIBRARY_PATH at process start, so run.py starts without it and
    # receives the inherited value under another name, for the L=1 children only.
    local status=0 stray
    stray=$(env -u LD_LIBRARY_PATH E14_INHERITED_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
        timeout -k 5s 240s /usr/bin/python3 -E -s -B run.py out 2>&1 | wc -c) || status=$?
    echo "run.py exit: $status"
    echo "run.py stray output bytes (withheld): $((stray))"
    local name
    for name in out/run.json out/e13a/result.json; do
        if [[ -f $name ]]; then
            echo "--- $name"
            cat "$name"
            sha256sum "$name"
        else
            echo "--- $name: absent"
        fi
    done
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
