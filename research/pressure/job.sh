#!/usr/bin/env bash
# E09/E09b wrapper, run from research/pressure/ with ../queue/ and ../domain/ beside it. No
# account, user, host or job identifiers belong in this file.
#   bash job.sh build              login node: build, offline machine code, toolchain record
#   sbatch [options] job.sh STUDY  one-GPU job (run.py out STUDY), STUDY=e09|e09b
#   bash job.sh sanitize DIR [RE]  ../domain/job.sh sanitize: strip private provenance, scan
#   bash job.sh reconcile DIR      check one job's provenance and evidence hashes against the
#                                  pre-submission manifest and build record
set -euo pipefail
umask 077
fail() { echo "FAIL: $*" >&2; exit 1; }

build() {
    module load cuda/12.6.2
    (cd ../domain && grep -E ' (wide\.frag|base\.vert)\.spv$' shaders.sha256 | sha256sum -c --quiet)
    bash build.sh >build.log 2>&1 || { cat build.log >&2; fail 'build.sh failed'; }
    ptxas -arch=sm_80 -v wide.ptx -o wide.cubin >wide.ptxas.log 2>&1 ||
        { cat wide.ptxas.log >&2; fail 'ptxas wide'; }
    cuobjdump -sass wide.cubin >wide.sass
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
    } >env.txt
    sha256sum host wide.{ptx,cubin,sass,ptxas.log} env.txt build.log >build.sha256
    cat env.txt build.sha256
}

reconcile() {
    python3 - "${1:?evidence directory}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def table(name):
    return {l.split(None, 1)[1].strip(): l.split()[0] for l in (root / name).read_text().splitlines()}
manifest, build = table("manifest.sha256"), table("build.sha256")
# run.py records paths relative to pressure/; the manifest is relative to research/.
record = {n[len("pressure/"):] if n.startswith("pressure/") else "../" + n: h
          for n, h in manifest.items()}
record.update(build)
recorded = json.loads((root / "out/provenance.json").read_text())["sha256"]
bad = ["provenance %s" % n for n, h in recorded.items() if record.get(n) != h]
# Every runtime dependency outside pressure/ must be in the manifest (checked in the job).
bad += ["not in manifest: %s" % n for n in ("domain/run.py", "queue/analyze.py", "queue/run.py")
        if n not in manifest]
# run.py records the built directory, ../queue and three ../domain files; the rest of the
# staged ../domain is covered only by the in-job manifest check.
suffixes = (".spv", ".cu", ".vert", ".frag", ".cpp", ".hpp", ".py", ".sh", ".ptx")
required = {n for n in record if n.endswith(suffixes) and not n.startswith("../domain/")}
required |= {"host", "wide.ptx", "../domain/wide.cu", "../domain/wide.frag.spv",
             "../domain/base.vert.spv"}
bad += ["not in provenance: %s" % n for n in sorted(required) if n not in recorded]
lock = root / "out/lock.json"
if lock.is_file() and json.loads(lock.read_text())["sha256"] != recorded:
    bad.append("lock.json hashes")
processes = json.loads((root / "out/status.json").read_text())["processes"]
for process in processes:
    for key, value in process.items():
        if key.endswith("_sha256"):
            path = root / "out" / (process["name"] + "." + key[:-len("_sha256")])
            if not path.is_file() or digest(path) != value:
                bad.append("evidence %s" % path.name)
if bad:
    sys.exit("reconcile failed: " + "; ".join(bad))
print("reconciled: %d provenance hashes, %d processes" % (len(recorded), len(processes)))
PY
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

run() {
    local study=$1
    cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the built pressure directory}"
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
    echo "study: $study"
    uname -sr
    python3 -V
    echo "gpu: $(smi name,driver_version,compute_mode,memory.total)"
    (cd .. && sha256sum -c --quiet manifest.sha256) &&
        sha256sum -c --quiet build.sha256 || fail 'staged files differ from the pre-submission record'
    cat env.txt
    process_env

    local status=0
    timeout -k 5s 240s python3 -B run.py out "$study" >run.stdout 2>run.stderr || status=$?
    cat run.stdout
    cat run.stderr >&2
    echo "run.py exit: $status"
    find out -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
    sha256sum run.stdout run.stderr
    date -u +%FT%TZ
    exit "$status"
}

case ${1:-} in
    build) build ;;
    sanitize) exec bash "$(dirname "$0")/../domain/job.sh" sanitize "${@:2}" ;;
    reconcile) reconcile "${2:-}" ;;
    e09 | e09b) run "$1" ;;
    *) fail 'usage: job.sh build | e09 | e09b | sanitize DIR [RE] | reconcile DIR' ;;
esac
