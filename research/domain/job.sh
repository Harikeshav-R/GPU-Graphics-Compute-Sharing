#!/usr/bin/env bash
# E06/E07/E08 wrapper, run from research/domain/ with ../queue/ beside it. No account,
# user, host or job identifiers belong in this file.
#   bash job.sh build              login node: build, offline machine code, toolchain record
#   sbatch [options] job.sh STUDY  one-GPU job (run.py out STUDY), STUDY=e06|e06b|e07|e08
#   bash job.sh sanitize DIR [RE]  strip private provenance from fetched evidence in DIR, then
#                                  fail if identifiers (or the extra regex RE) remain
#   bash job.sh reconcile DIR      check one job's provenance and evidence hashes against the
#                                  pre-submission manifest and build record
set -euo pipefail
umask 077
fail() { echo "FAIL: $*" >&2; exit 1; }

build() {
    module load cuda/12.6.2
    sha256sum -c --quiet shaders.sha256
    bash build.sh >build.log 2>&1 || { cat build.log >&2; fail 'build.sh failed'; }
    local k cuda_h vk=/usr/include/vulkan/vulkan_core.h
    for k in base clock wide; do
        ptxas -arch=sm_80 -v "$k.ptx" -o "$k.cubin" >"$k.ptxas.log" 2>&1 ||
            { cat "$k.ptxas.log" >&2; fail "ptxas $k"; }
        cuobjdump -sass "$k.cubin" >"$k.sass"
    done
    cuda_h=$(dirname "$(dirname "$(command -v nvcc)")")/include/cuda.h

    # ASan/UBSan over replay.cpp, the only GPU-independent native program (host needs the
    # device). The system g++ lacks the sanitizer runtimes; the gcc module has them.
    local tmp
    tmp=$(mktemp -d)
    (
        module load gcc/13.2.0
        g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
            replay.cpp -o "$tmp/sanitized"
        g++ -std=c++17 -O3 replay.cpp -o "$tmp/plain"
        # one request per kind: base, wide, and an (inexact) clock record
        python3 -c 'print("0 16 1 2 2 0 0\n1 16 1 2 2 0 0\n2 0 1 32 803" + " 0" * 803)' >"$tmp/in"
        got=$("$tmp/sanitized" <"$tmp/in")
        [[ $got == $'0\n0\n0' && $got == "$("$tmp/plain" <"$tmp/in")" ]]
    ) >sanitizer.log 2>&1 || { cat sanitizer.log >&2; fail 'replay sanitizer check'; }
    rm -rf "$tmp"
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
        echo 'address+undefined sanitizer (replay.cpp, gcc/13.2.0): passed'
    } >env.txt
    sha256sum host {base,clock,wide}.{ptx,cubin,sass,ptxas.log} env.txt build.log sanitizer.log \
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

reconcile() {
    python3 - "${1:?evidence directory}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def table(name):
    return {l.split(None, 1)[1].strip(): l.split()[0] for l in (root / name).read_text().splitlines()}
manifest, build = table("manifest.sha256"), table("build.sha256")
# run.py records paths relative to domain/; the manifest is relative to research/.
record = {n[len("domain/"):] if n.startswith("domain/") else "../" + n: h
          for n, h in manifest.items()}
record.update(build)
recorded = json.loads((root / "out/provenance.json").read_text())["sha256"]
bad = ["provenance %s" % n for n, h in recorded.items() if record.get(n) != h]
suffixes = (".spv", ".cu", ".vert", ".frag", ".cpp", ".hpp", ".py", ".sh")
bad += ["not in provenance: %s" % n for n in record
        if (n.endswith(suffixes) or n == "host" or n.endswith(".ptx")) and n not in recorded]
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
        __GL_SYNC_TO_VBLANK LD_PRELOAD DOMAIN_BRACKETS; do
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
    cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the built domain directory}"
    [[ ${SLURM_JOB_GPUS:-} =~ ^[0-9]+$ ]] || fail 'need exactly one allocated GPU'
    [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[0-9a-f-]+)$ ]] || fail 'need one CUDA visibility token'
    unset DISPLAY WAYLAND_DISPLAY CUDA_LAUNCH_BLOCKING
    export PYTHONDONTWRITEBYTECODE=1
    unset DOMAIN_BRACKETS
    if [[ $study == e06b ]]; then export DOMAIN_BRACKETS=1; fi # host logs clock brackets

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
    sanitize) sanitize "${@:2}" ;;
    reconcile) reconcile "${2:-}" ;;
    e06 | e06b | e07 | e08) run "$1" ;;
    *) fail 'usage: job.sh build | e06 | e06b | e07 | e08 | sanitize DIR [RE] | reconcile DIR' ;;
esac
