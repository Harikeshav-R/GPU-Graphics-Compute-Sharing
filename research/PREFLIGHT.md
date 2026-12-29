# A02 — Ascend single-GPU preflight

**2026-12-29 · Passed once, sequential tests.** Can an ordinary Ascend job run a native CUDA kernel and a hardware-backed headless desktop OpenGL draw on the same GPU, with known correct results? **Yes for this allocation.** The CUDA process exited before the GL process started. This is not evidence of concurrent execution, time slicing, interop, partitioning or training speedup.

## Scope and provenance

- Followed [A01](ACCESS.md) and the [OSC preflight](OSC.md). Two active Ascend projects were available; the user selected the charge account and approved one GPU for up to ten minutes. No other jobs, `vis`, `nsight`, system or driver changes. No MPS setup or permission changes. The account, login, job ID, host, raw UUID and private staging path are intentionally omitted. The authorized user can correlate the UTC window and job name with OSC accounting.
- Base `bc485e2` plus local F01 research records (README, STATUS, PLAN, ACCESS, OSC, WORKLOAD, SUPPORT, VUDA and EXPERIMENT) and the three uncommitted inputs below. Source SHA-256 values matched on the workstation and Ascend. Only these test files were staged under a private temporary home directory. Binaries and staging files were removed after collecting the results. This record preserves the relevant observations, not a raw log.

| Input | SHA-256 at execution |
| --- | --- |
| [cuda.cu](preflight/cuda.cu) | `cc2a29352dd74130adec23de46569365aff847e325b93360bc66aee7d9a7d6d7` |
| [egl.cpp](preflight/egl.cpp) | `cf395f353cff36a70f3f6405a181c29643dcda5ade488da621e957343d62f8b8` |
| [run.sh](preflight/run.sh) | `9ac43f745551c16158e6f6fedba4015225cd06e668d534c52696945bdbf2d451` |

## Method

Ascend login: Slurm 26.05.6, g++ 11.5.0, `cuda/12.6.2` (nvcc V12.6.77). Checked `OSCprojects`, Slurm associations, `sinfo -h -p debug-nextgen -o '%P %a %l %t %D'`, headers and GLVND libraries before submission. Both builds ran on the login node; neither probe ran there. The CUDA stub library is a link-time input only. From the staged directory, with `ACCOUNT` standing for the approved account, these are the build, allocation and accounting commands (terminal redaction omitted):

```bash
set -eo pipefail
umask 077
module load cuda/12.6.2
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
sha256sum cuda.cu egl.cpp run.sh
nvcc -std=c++17 -arch=sm_80 cuda.cu -o cuda-check
g++ -std=c++17 -Wall -Wextra -I"$cuda/include" egl.cpp -L"$cuda/lib64/stubs" -lcuda -lEGL -lOpenGL -o egl
bash -n run.sh
sha256sum cuda-check egl
srun --account="${ACCOUNT:?approved project required}" --partition=debug-nextgen \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-node=1 --time=00:10:00 \
  --job-name=gl-preflight --immediate=240 bash -c 'set -e; date -u +%FT%TZ; printf "%s\n" "$SLURM_JOB_ID" > jobid; uname -smr; grep PRETTY_NAME /etc/os-release; rpm -q libglvnd-egl libglvnd-opengl || :; bash run.sh; date -u +%FT%TZ' </dev/null
sacct -X -j "$(<jobid)" -P -o State,Elapsed,ExitCode,AllocTRES,Timelimit,Partition
```

No random inputs or seeds. The wrapper clears display variables, retains Slurm's CUDA mask, obtains the sole CUDA-visible device's [16-byte UUID](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html) and queries [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/) only by that UUID. It requires non-MIG operation and runs CUDA first so EGL has an established identity to match. CUDA and graphics use separate processes and independent buffers.

- **CUDA oracle:** 100,003 unsigned 32-bit elements, 256 threads per block, partial final block. Input `i * 2654435761 + 12345` modulo 2³². Compute `input * 1664525 + 1013904223 + i` modulo 2³², synchronize, copy back and compare every word to a CPU calculation with 64-bit intermediates.
- **GL oracle:** select a unique hardware device before opening its display, check the initialized display points back to it and verify the current GL context UUID where exposed. Use surfaceless EGL and an RGBA8 64×64 framebuffer. Clear to `(32,64,96,255)`, disable dithering, draw a flat triangle `(208,160,112,255)` with pixel-space vertices `(8,8)`, `(48.5,8)`, `(8,48.5)`. No center lies on an edge. Expect 820 pixels with `x >= 8`, `y >= 8`, `x+y <= 55` and 3,276 background pixels, comparing all four channels after `glReadPixels`.

## Observations

| Check | Observed |
| --- | --- |
| Slurm | `srun` submitted 22:05:05 UTC; in-task timestamps 22:05:18–22:05:19 UTC. `sacct`: `COMPLETED`, exit `0:0`, elapsed `00:00:03`, limit `00:10:00`, `debug-nextgen`, 1 node, 4 CPUs, 16,108 M memory, 1 A100, `billing=4`. Allocation elapsed time is not GPU execution time or a monetary cost. |
| Compute environment | RHEL 9.6, Linux `5.14.0-570.154.1.el9_6.x86_64`; x86-64 libglvnd EGL/OpenGL `1.3.4-1.el9`. NVIDIA A100-PCIE-40GB, 40,960 MiB, compute capability 8.0, driver 580.95.05, compute mode Default, MIG Disabled. CUDA runtime API 12.6, driver API 13.0. |
| Assignment and identity | Slurm GPU token `0`, CUDA visibility `0`, exactly one CUDA device. UUID matched NVML; PCI address `25:00.0` agreed. EGL enumerated **four** devices, **one** direct [EGL_DEVICE_UUID_EXT](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_device_persistent_id.txt) match. The [display device](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_device_query.txt) matched the selection. The live context reported one [GL_DEVICE_UUID_EXT](https://registry.khronos.org/OpenGL/extensions/EXT/EXT_external_objects.txt), equal to CUDA. No ordinal fallback needed. |
| Native CUDA | **100,003 / 100,003 correct.** |
| Graphics | EGL 1.5, vendor `NVIDIA Corporation` (GL), renderer `NVIDIA A100-PCIE-40GB/PCIe/SSE2`, desktop OpenGL `4.6.0 NVIDIA 580.95.05`. **820 foreground, 3,276 background, zero mismatches.** |

## Interpretation and next decision

Use direct device EGL on Ascend for the next authorized measurement check. The four EGL handles are not evidence of four assigned GPUs. [Slurm GPU IDs, CUDA ordinals and device minors can differ](https://slurm.schedmd.com/gres.html#GPU_Management). Allocation attribution relies on Slurm's one-GPU step and unmodified visibility mask, not an independent administrator mapping. The physical CUDA–GL match is direct. Do not assume `egl0` is the right device in the [actual simulator](WORKLOAD.md); verify its initialized display and context in each child process. This test did not load RLinf, LIBERO or MuJoCo, check MPS or other-client activity, test the alternate EGL CUDA-handle branch, or establish general support across nodes.

**Next, separate approval required:** qualify whether [E01](EXPERIMENT.md) can observe isolated CUDA kernels, offscreen GL draws without swaps and GPU context switches with OSC's `nsight` option. Verify attribution and available counters before comparing asynchronous submissions. If only submission times or overlapping ranges are visible, spatial co-execution remains unresolved.
