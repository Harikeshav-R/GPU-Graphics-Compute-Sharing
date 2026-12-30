#!/usr/bin/env bash
# E12 wrapper, run from research/split/ (or a staged copy of the research/ layout). No account,
# user, host or job identifiers belong in this file. Steps, in order:
#   1. workstation   bash job.sh stage NEWDIR REV   copy exactly the needed files into NEWDIR,
#                    laid out as research/, with NEWDIR/base-revision (the full commit of REV)
#                    and NEWDIR/manifest.sha256; transfer NEWDIR privately
#   2. login node    cd NEWDIR/split && bash job.sh build       the one build the job runs
#   3. login node    in NEWDIR/split: sbatch --account="$ACCOUNT" --partition=debug-nextgen \
#                      --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --time=00:05:00 \
#                      --job-name=e12 --output=job.log job.sh run
#                    once. No retries.
#   4. workstation   fetch split/ (with ../manifest.sha256 and ../base-revision), then
#                    bash job.sh sanitize DIR [RE]   strip private provenance from DIR, scan
set -euo pipefail
umask 077
fail() { echo "FAIL: $*" >&2; exit 1; }

# Everything the build and the job read, relative to research/.
STAGED=(
    queue/analyze.py queue/run.py queue/kernel.cu
    domain/run.py domain/shaders.sha256 domain/base.vert.spv domain/base.frag.spv
    domain/graphics.cpp domain/ptx.cpp domain/common.hpp domain/native.hpp domain/oracle.hpp
    bridge/gl.hpp bridge/gl.cpp
    split/run.py split/job.sh split/build.sh split/host.cpp
)

check_shaders() {
    (cd "$1" && grep -E ' base\.(vert|frag)\.spv$' shaders.sha256 | sha256sum -c --quiet)
}

stage() {
    local dest=${1:?new staging directory} rev=${2:?base revision} name
    [[ ! -e $dest ]] || fail "$dest exists"
    rev=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --verify "$rev^{commit}") ||
        fail 'unknown base revision'
    mkdir -p "$dest"
    dest=$(cd "$dest" && pwd)
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    check_shaders domain
    for name in "${STAGED[@]}"; do
        mkdir -p "$dest/$(dirname "$name")"
        cp "$name" "$dest/$name"
    done
    echo "$rev" >"$dest/base-revision"
    (cd "$dest" && sha256sum "${STAGED[@]}" base-revision >manifest.sha256)
    echo "staged ${#STAGED[@]} files, base-revision and manifest.sha256"
}

build() {
    cd "$(dirname "${BASH_SOURCE[0]}")"
    [[ ! -e host ]] || fail 'already built; stage a new directory'
    module load cuda/12.6.2
    (cd .. && sha256sum -c --quiet manifest.sha256) || fail 'staged files differ from the manifest'
    check_shaders ../domain
    bash build.sh >build.log 2>&1 || { cat build.log >&2; fail 'build.sh failed'; }
    ptxas -arch=sm_80 -v base.ptx -o base.cubin >base.ptxas.log 2>&1 ||
        { cat base.ptxas.log >&2; fail 'ptxas base'; }
    cuobjdump -sass base.cubin >base.sass
    local cuda_h vk=/usr/include/vulkan/vulkan_core.h
    cuda_h=$(dirname "$(dirname "$(command -v nvcc)")")/include/cuda.h
    {
        grep PRETTY_NAME /etc/os-release
        uname -r
        getconf GNU_LIBC_VERSION
        nvcc --version | tail -n 2
        g++ --version | head -n 1
        python3 -V
        rpm -q vulkan-headers vulkan-loader libglvnd libglvnd-devel libglvnd-egl libglvnd-opengl || true
        grep -E '^#define CUDA_VERSION ' "$cuda_h"
        grep -E '^#define VK_(HEADER_VERSION|NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION) ' "$vk"
    } >env.txt
    sha256sum host base.{ptx,cubin,sass,ptxas.log} base.{vert,frag}.spv env.txt build.log \
        >build.sha256
    cat env.txt build.sha256
}

sanitize() {
    local dir=${1:?evidence directory} extra=${2:-}
    python3 - "$dir/out/provenance.json" <<'PY'
import json, os, sys
path = sys.argv[1]
if os.path.exists(path):
    with open(path) as f:
        data = json.load(f)
    for key in ("node", "cwd", "env"):
        data.pop(key, None)
    with open(path, "w") as f:
        f.write(json.dumps(data, indent=1) + "\n")
PY
    local pattern='GPU-[0-9a-f]{8}-|/users/|/home/|/Users/|/fs/|SLURM_JOB|\.osc\.edu'
    local found=0
    grep -rnE "$pattern${extra:+|$extra}" "$dir" || found=$?
    [[ $found == 1 ]] || fail 'identifiers remain (listed above) or the scan failed'
    echo 'sanitizer check: no identifier matches'
}

# Launch-relevant variables of this process only; a value holding a path is not printed.
process_env() {
    local name
    for name in CUDA_LAUNCH_BLOCKING CUDA_DEVICE_MAX_CONNECTIONS CUDA_MODULE_LOADING \
        CUDA_CACHE_DISABLE CUDA_FORCE_PTX_JIT CUDA_DISABLE_PTX_JIT CUDA_AUTO_BOOST \
        CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE VK_ICD_FILENAMES \
        VK_DRIVER_FILES VK_INSTANCE_LAYERS VK_LAYER_PATH EGL_PLATFORM \
        __EGL_VENDOR_LIBRARY_FILENAMES __EGL_VENDOR_LIBRARY_DIRS __GL_THREADED_OPTIMIZATIONS \
        __GL_SYNC_TO_VBLANK __GL_YIELD LD_PRELOAD; do
        if [[ -z ${!name+x} ]]; then
            echo "env $name: unset"
        elif [[ ${!name} == */* ]]; then
            echo "env $name: set (value withheld)"
        else
            echo "env $name=${!name}"
        fi
    done
}

run() {
    cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the built split directory}"
    [[ ${SLURM_JOB_GPUS:-} =~ ^[0-9]+$ ]] || fail 'need exactly one allocated GPU'
    [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[0-9a-f-]+)$ ]] || fail 'need one CUDA visibility token'
    unset DISPLAY WAYLAND_DISPLAY CUDA_LAUNCH_BLOCKING
    export PYTHONDONTWRITEBYTECODE=1

    # A numeric CUDA_VISIBLE_DEVICES is not an nvidia-smi index: resolve the sole
    # visible device to its full UUID through the CUDA driver API.
    local uuid
    uuid=$(timeout -k 5s 30s python3 - <<'PY'
import ctypes, sys, uuid
cuda = ctypes.CDLL("libcuda.so.1")
def ok(result):
    if result:
        sys.exit("CUDA error %d" % result)
count, device, raw = ctypes.c_int(), ctypes.c_int(), (ctypes.c_ubyte * 16)()
ok(cuda.cuInit(0))
ok(cuda.cuDeviceGetCount(ctypes.byref(count)))
if count.value != 1:
    sys.exit("need exactly one CUDA-visible device")
ok(cuda.cuDeviceGet(ctypes.byref(device), 0))
ok(cuda.cuDeviceGetUuid_v2(raw, device))
print("GPU-%s" % uuid.UUID(bytes=bytes(raw)))
PY
    )
    smi() { nvidia-smi -i "$uuid" --query-gpu="$1" --format=csv,noheader 2>/dev/null; }
    [[ $(smi uuid) == "$uuid" ]] || fail 'CUDA and NVML UUIDs differ'
    [[ $(smi mig.mode.current) == Disabled ]] || fail 'need a full, non-MIG GPU'
    export CUDA_VISIBLE_DEVICES=$uuid

    date -u +%FT%TZ
    echo "study: e12"
    echo "base revision: $(cat ../base-revision)"
    uname -sr
    python3 -V
    echo "gpu: $(smi name,driver_version,compute_mode,memory.total)"
    (cd .. && sha256sum -c --quiet manifest.sha256) &&
        sha256sum -c --quiet build.sha256 || fail 'staged files differ from the pre-submission record'
    cat env.txt
    process_env

    local status=0
    timeout -k 5s 240s python3 -B run.py out >run.stdout 2>run.stderr || status=$?
    cat run.stdout
    cat run.stderr >&2
    echo "run.py exit: $status"
    find out -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
    sha256sum run.stdout run.stderr
    date -u +%FT%TZ
    exit "$status"
}

case ${1:-} in
    stage) stage "${2:-}" "${3:-}" ;;
    build) build ;;
    run) run ;;
    sanitize) sanitize "${2:-}" "${3:-}" ;;
    *) fail 'usage: job.sh stage NEWDIR REV | build | run | sanitize DIR [RE]' ;;
esac
