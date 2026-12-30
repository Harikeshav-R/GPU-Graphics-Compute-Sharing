#!/usr/bin/env bash
# E03/E04/E05 wrapper. No account, user, host or job identifiers belong in this file.
#   bash job.sh build              login node, cuda module available: build and record the toolchain
#   sbatch [options] job.sh        E03 one-GPU job (run.py), submitted from the built directory
#   sbatch [options] job.sh e04    E04 one-GPU job (compare.py run), same gates
#   sbatch [options] job.sh e05    E05 one-GPU job (bursts.py run), same gates and records as E04
#   bash job.sh sanitize DIR [RE]  strip private provenance from fetched evidence in DIR, then
#                                  fail if identifiers (or the extra regex RE) remain
set -euo pipefail
umask 077
fail() { echo "FAIL: $*" >&2; exit 1; }

build() {
    module load cuda/12.6.2
    bash build.sh >build.log 2>&1 || { cat build.log >&2; fail 'build.sh failed'; }
    ptxas -arch=sm_80 -v kernel.ptx -o kernel.cubin
    cuobjdump -sass kernel.cubin > kernel.sass

    # ASan/UBSan over the only GPU-independent native program (host needs the device).
    # The system g++ lacks the sanitizer runtimes; the gcc module has them.
    local tmp
    tmp=$(mktemp -d)
    (
        module load gcc/13.2.0
        g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
            oracle.cpp -o "$tmp/sanitized"
        g++ -std=c++17 -O3 oracle.cpp -o "$tmp/plain"
        input=$'1 0\n16 1\n1000 4294967295\n1000 42'
        got=$("$tmp/sanitized" <<<"$input")
        [[ $got == "$("$tmp/plain" <<<"$input")" ]]
    ) >sanitizer.log 2>&1 || { cat sanitizer.log >&2; fail 'oracle sanitizer check'; }
    rm -rf "$tmp"

    local cuda_h vk=/usr/include/vulkan/vulkan_core.h
    cuda_h=$(dirname "$(dirname "$(command -v nvcc)")")/include/cuda.h
    {
        grep PRETTY_NAME /etc/os-release
        uname -r
        getconf GNU_LIBC_VERSION
        nvcc --version | tail -n 2
        g++ --version | head -n 1
        python3 -V
        rpm -q vulkan-headers vulkan-loader libglvnd
        grep -E '^#define CUDA_VERSION ' "$cuda_h"
        grep -E '^#define VK_(HEADER_VERSION|NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION) ' "$vk"
        echo 'address+undefined sanitizer (oracle.cpp, gcc/13.2.0): passed'
    } > env.txt
    sha256sum host kernel.ptx kernel.cubin kernel.sass env.txt build.log sanitizer.log > build.sha256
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

# run PROGRAM [ARG...]: gate on the assigned GPU, then run `python3 -B PROGRAM ARG... out`.
run() {
    cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the staging directory}"
    [[ ${SLURM_JOB_GPUS:-} =~ ^[0-9]+$ ]] || fail 'need exactly one allocated GPU'
    [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[0-9a-f-]+)$ ]] || fail 'need one CUDA visibility token'
    unset DISPLAY WAYLAND_DISPLAY CUDA_LAUNCH_BLOCKING
    export CXX=g++  # analyze.py builds oracle.cpp during the pilot
    command -v "$CXX" >/dev/null || fail 'no C++ compiler on the compute node'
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
    uname -sr
    python3 -V
    echo "gpu: $(smi name,driver_version,compute_mode,memory.total)"
    sha256sum -c --quiet manifest.sha256 build.sha256 || fail 'staged files differ from the pre-submission record'
    cat env.txt
    if [[ $1 != run.py ]]; then process_env; fi

    local status=0
    timeout -k 5s 240s python3 -B "$@" out >run.stdout 2>run.stderr || status=$?
    cat run.stdout
    cat run.stderr >&2
    echo "$1 exit: $status"
    find out -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
    sha256sum run.stdout run.stderr
    date -u +%FT%TZ
    exit "$status"
}

# Launch-relevant variables of this process only; a value holding a path is not printed.
process_env() {
    local name
    for name in CUDA_LAUNCH_BLOCKING CUDA_DEVICE_MAX_CONNECTIONS CUDA_MODULE_LOADING \
        CUDA_CACHE_DISABLE CUDA_FORCE_PTX_JIT CUDA_DISABLE_PTX_JIT CUDA_AUTO_BOOST \
        CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE VK_ICD_FILENAMES \
        VK_DRIVER_FILES VK_INSTANCE_LAYERS VK_LAYER_PATH __GL_THREADED_OPTIMIZATIONS \
        __GL_SYNC_TO_VBLANK LD_PRELOAD; do
        if [[ -z ${!name+x} ]]; then
            echo "env $name: unset"
        elif [[ ${!name} == */* ]]; then
            echo "env $name: set (value withheld)"
        else
            echo "env $name=${!name}"
        fi
    done
}

case ${1:-run} in
    build) build ;;
    sanitize) sanitize "${@:2}" ;;
    run) run run.py ;;
    e04) run compare.py run ;;
    e05) run bursts.py run ;;
    *) fail 'usage: job.sh [build | e04 | e05 | sanitize DIR [RE]]' ;;
esac
