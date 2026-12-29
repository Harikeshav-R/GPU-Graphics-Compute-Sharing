# Supported mechanisms: CUDA and OpenGL co-execution on one NVIDIA GPU

Documentation review, 2026-12-29. **Doc** marks what a source states, **Inference** marks our reading of it, **Unknown** marks what no reviewed source settles. The separate [A02 preflight](PREFLIGHT.md) checked sequential execution, not scheduling. VUDA and measurement tooling are covered elsewhere.

## Bottom line

- **Doc:** CUDA–OpenGL interop provides resource sharing and ordering. No reviewed source says it provides concurrent execution.
- **Doc:** NVIDIA states that kernels from different CUDA contexts cannot run concurrently without MPS, and that the graphics/compute (GR) engine runs one context at a time across the whole GPU, including "multiple different APIs" (the example is D3D12 plus CUDA).
- **Inference:** a stock native-CUDA plus OpenGL process should be expected to time-slice on the GR engine. This is stronger than "not guaranteed". It describes the current documented software, not a hardware limit: the hardware does run compute and graphics together when both sit in one graphics context.
- **Doc:** CUDA in Graphics (CIG) documents graphics-client handoffs for **D3D12 and Vulkan**. No OpenGL handoff was found.
- **Unknown:** Vulkan CIG availability on the target Linux driver and GPU.
- MPS, Green Contexts and streams arrange CUDA work relative to other CUDA work. None is documented to co-schedule it with an OpenGL context. MIG can separate them spatially, but only on a few GPUs and with administrator setup.

## Versions reviewed

| Source | Version |
| --- | --- |
| [CUDA Toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | 13.5 Update 1; driver branch R620 |
| [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) | v13.5, updated 2026-10-31 |
| [Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html), [Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/index.html) | 13.5 |
| [MPS](https://docs.nvidia.com/deploy/mps/latest/index.html), [MIG User Guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/) | "latest", updated 2026-11-11 and 2026-11-04 |
| [Nsight Graphics](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-ui.html) | v2026.4 |
| [OpenGL core specification](https://registry.khronos.org/OpenGL/specs/gl/glspec46.core.pdf) | 4.6, 2022-05-05 |
| [Vulkan specification](https://docs.vulkan.org/spec/latest/) | "latest" at access |

"Latest" pages move; recheck them against the installed driver.

## 1. Scheduling between a CUDA context and a graphics context

**Doc**

- [MPS, Architecture](https://docs.nvidia.com/deploy/mps/latest/architecture.html): work from queues of the same CUDA context can execute concurrently on the compute engine; a time-sliced scheduler handles different CUDA contexts, and their work "cannot execute concurrently".
- [Nsight Graphics, GPU Trace UI, "Context Row"](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-ui.html): using several APIs, such as D3D12 and CUDA, can create several contexts, and "The GR Engine (combining Graphics and Compute) can execute only one of these contexts at a time across the entire GPU."
- Same page, "CUDA Interop": traditional CUDA alongside D3D12 or Vulkan appears as separate graphics and CUDA contexts, with switches between them. "CUDA in Graphics": CIG shares the graphics context instead.
- Same page, "Per-Queue Events": graphics, compute and copy engines can execute in parallel through separate queues.

**Reconciliation (Inference).** The one-context rule concerns contexts; the parallel-engines statement concerns queues and engines. A copy-engine transfer overlapping a draw is therefore possible and is **not** evidence of kernel/render co-execution. The named examples are D3D12 and Vulkan; applying the rule to CUDA plus OpenGL is our extrapolation.

The 13.5 Programming Guide ([feature survey 3.5.4.1](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/feature-survey.html)) also distinguishes "CUDA contexts and the GPU contexts used by the 3D APIs" and describes only data exchange between them. The guide pages checked (asynchronous execution, Green Contexts, interop) say nothing on CUDA-versus-OpenGL scheduling. That silence is not support either way.

## 2. CUDA–OpenGL interop

**Doc** ([Programming Guide 4.22.1](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html), [driver graphics interop](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPHICS.html), [runtime equivalent](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__INTEROP.html))

- GL buffers, textures and renderbuffers are registered once per CUDA context, then mapped, used and unmapped. The GL context must be current on the calling thread. Multisampled renderbuffers cannot be registered ([driver GL API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GL.html)).
- Accessing a resource through GL while it is mapped is undefined.
- **Map:** "any graphics calls issued before" it complete before later CUDA work in that stream begins.
- **Unmap:** CUDA work issued earlier in that stream completes before later graphics work begins.

**Inference.** These are ordering barriers. The map guarantee covers all prior graphics calls, not just ones touching the resource. A kernel queued behind the map in that stream is ordered after earlier rendering. An independent stream avoids that particular dependency but does **not guarantee overlap**. The [reference workload](WORKLOAD.md) reads pixels to the host; do not introduce mapping into the first test.

**Deprecation nuance**

- Deprecated: the old buffer-object family (`cuGLRegisterBufferObject`, `cuGLMapBufferObject`, …), `cuGLInit`, `cuGLCtxCreate` and `cudaGLSetGLDevice` ([driver](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GL__DEPRECATED.html), [runtime](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__OPENGL__DEPRECATED.html), as of CUDA 3.0 or 5.0). A GL-specific CUDA context is no longer needed.
- **Not** marked deprecated: `cuGraphicsGLRegisterBuffer`/`Image`, `cuGLGetDevices`, the generic map/unmap calls, and runtime equivalents. The 13.5 Update 1 release notes list no platform deprecations.

**External memory route.** Guide section 4.22.2.1.10 also allows Vulkan to allocate and export memory and semaphores that both CUDA and OpenGL import, via [`GL_EXT_memory_object`](https://registry.khronos.org/OpenGL/extensions/EXT/EXT_external_objects.txt) and `GL_EXT_semaphore` (with `_fd` variants on Linux); [`GL_NV_timeline_semaphore`](https://registry.khronos.org/OpenGL/extensions/NV/NV_timeline_semaphore.txt) adds timelines. This changes allocation and synchronization, not which context executes the work (**Inference**).

**Headless.** [`EGL_NV_device_cuda`](https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt) maps an EGL device to a CUDA device. It is device identification, not scheduling.

**OpenGL specification.** Section 2.1: commands are processed in the order received, with possibly delayed effects. That defines GL semantics; it says nothing about CUDA or cross-context concurrency.

## 3. CUDA in Graphics (CIG)

**Doc**

- A CIG context is made with `cuCtxCreate` and `cigParams` ([context API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html)). [`CUcigDataType`](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html) lists a D3D12 command queue and an NVIDIA blob. The enum says “Vulkan and other NV clients”; the context API describes obtaining that blob from Vulkan. This wording alone provides no GL producer.
- Vulkan path: [`VK_NV_external_compute_queue`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_external_compute_queue.html) (revision 1, **not ratified**). `vkGetExternalComputeQueueDataNV` supplies the blob. The extension's stated purpose is "simultaneous execution" of the external API's work and Vulkan work; the `preferredQueue` is a scheduling hint. Synchronization and resource sharing still need ordinary interop, and `vkDeviceWaitIdle` does not drain the external queue.
- CIG **streams** ([stream API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html), `cuStreamBeginCaptureToCig`) record CUDA work into a D3D12 command list or Vulkan command buffer, where it executes in order with the graphics commands. They are an integration mechanism, not by themselves a concurrency promise.
- Restrictions: CIG and execution-affinity (SM-count) context parameters are mutually exclusive. Shared memory is limited on a CIG context (`CU_LIMIT_SHMEM_SIZE`); a kernel exceeding it takes a fallback path or, if fallback is disabled, fails to launch.
- History: the [12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) announce "initial support" on **Windows x64**, Ampere and Blackwell GeForce-class. The [12.9 notes](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html) extend CIG to Vulkan and name no platform.
- A D3D12 consumer's page, [TensorRT-RTX simultaneous compute and graphics](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/compute-graphics.html), says simultaneous workloads are unsupported on Turing, limits shared memory (48 KiB on Ampere/Ada), and gives CUDA 12.6 / driver 555 as the CiG minimum. The latter does not match the 12.8 "initial support" wording.

**Linux status: Unknown.** No NVIDIA statement found either way. One [open user report](https://github.com/NVIDIA/open-gpu-kernel-modules/issues/989) (2025-12-29, no replies) says an RTX 4090 on Ubuntu 24.04, driver 590.44.01, reports both Vulkan and D3D12 CIG unsupported. It is one unverified setup, not a platform policy. Query `CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED` and `..._CIG_STREAMS_SUPPORTED` on the target.

**Documentation limits.** The 13.5 Programming Guide's interop chapter does not mention CIG; the CIG context and parameter entries in the API reference list no supported operating systems or GPUs.

**Inference.** The native EGL/OpenGL path exposes no Vulkan or D3D12 queue handoff. Importing Vulkan memory into GL (section 2) does not turn the GL context into a CIG client. [Translating GL to Vulkan](VUDA.md) would change the rendering backend.

## 4. Streams and queues

- **Doc:** CUDA streams *may* run concurrently given no dependencies or implicit synchronization and enough resources ([Guide 3.1.3](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-host-programming.html)). Priorities are hints and do not preempt running work. A stream belongs to a CUDA context, so it cannot order or co-schedule GL work except through interop calls.
- **Doc:** Vulkan work without explicit ordering [may overlap or execute out of order](https://docs.vulkan.org/spec/latest/chapters/cmdbuffers.html) (permission, not a promise), and [queue priority](https://docs.vulkan.org/spec/latest/chapters/devsandqueues.html) gives no specific scheduling guarantee.
- CPU-asynchronous GL and CUDA calls are not evidence of GPU overlap.

## 5. MPS

**Doc** ([architecture](https://docs.nvidia.com/deploy/mps/latest/architecture.html), [limitations](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html))

- Lets kernels from different **CUDA** client processes run concurrently. Linux and QNX only.
- The limitations page says only one user may have an active MPS server (the opt-in MPS v3 interface supports several), and an abruptly killed client can disturb others. The documented system-wide multi-user setup is run as root.
- The reviewed pages do not mention OpenGL or graphics clients.

**Inference.** MPS does not merge a graphics context with CUDA clients, so it does not address this problem. It could matter separately if several CUDA processes (simulators, learner) share the GPU.

## 6. Green Contexts

**Doc** ([Guide 4.7](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html))

- Partitions SMs and work queues among CUDA execution contexts to reduce interference. Runtime exposure since 13.1.
- "Even when different SM resources and work queues are provisioned per green context, concurrent execution of independent GPU work is not guaranteed."

**Inference.** It can cap CUDA's SMs, but no documented call assigns SMs to OpenGL or changes CUDA-versus-graphics context scheduling. Leaving SMs unused by CUDA does not show that GL runs on them meanwhile.

## 7. MIG

**Doc** ([deployment considerations](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/deployment-considerations.html), [device names](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/mig-device-names.html))

- **In MIG mode**, "No graphics APIs are supported, except on `+gfx` profiles" of RTX PRO 6000, 5000 and 4500 Blackwell, and Thor iGPU (technology preview). This excludes A100 and H100 MIG instances; it says nothing about whole GPUs outside MIG mode.
- `+gfx` supports OpenGL and Vulkan, including headless EGL. Bare-metal MIG is Linux only. Changing MIG mode needs `CAP_SYS_ADMIN`; creating instances needs the `mig-config` capability.
- Cross-instance sharing is restricted: no CUDA IPC across GPU instances; with R570, P2P only between instances on the same GPU. From CUDA 12 / R570, one CUDA process can enumerate several GPU instances (one compute instance each).

**Inference.** Rendering in a `+gfx` instance and computing in another instance would be hardware-partitioned spatial sharing, a different design from dynamically sharing one SM pool. Zero-copy CUDA–GL interop across instances should not be assumed. Without root it needs a site-provided configuration.

## Summary

| Mechanism | Co-runs native CUDA with OpenGL? | Basis |
| --- | --- | --- |
| Graphics interop, external memory | Not provided; ordering and sharing only | Doc for function, Inference for concurrency |
| Streams, Green Contexts | No documented effect on GL | Doc scope, Inference |
| MPS | CUDA-to-CUDA only | Doc scope, Inference |
| CIG | D3D12/Vulkan handoffs documented; none found for GL | Doc scope |
| MIG `+gfx` | Separate hardware instances, listed GPUs only | Doc for support, Inference for design |
| Undocumented mechanisms | Not assessed here | — |

"No supported path found" is a finding about the reviewed documentation, not proof of impossibility.

## Unknowns and follow-up checks

1. Target GPU model, driver, open or proprietary kernel module, and MIG state.
2. Vulkan CIG attributes on that Linux setup, matching Vulkan extension and actual queue/context creation. A positive device attribute alone is insufficient.
3. Whether headless EGL rendering plus `cuGLGetDevices` and registration work on the allocation; the reviewed CUDA pages do not spell out EGL-context support.
4. A baseline trace distinguishing context switches, copy-engine overlap and real kernel/render overlap, to test the time-slicing inference for CUDA plus OpenGL.
5. An NVIDIA statement or release note on Linux CIG platform and GPU support.

## Follow-up 2026-12-29: R580 Linux gates and paths not covered above

**Target result after this source review:** [E02](PROGRESS.md) used 12.9.1 headers and observed both `CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED = 0` and absence of `VK_NV_external_compute_queue` on the allocated A100. The provisional `VK_NV_cuda_kernel_launch` extension was listed, **not** tested. This target measurement takes precedence over extrapolation from reports below.

Public sources only; this review queried nothing on Ascend. **Doc**, **Inference** and **Unknown** as above. **Reports** marks third-party driver dumps submitted to [vulkan.gpuinfo.org](https://vulkan.gpuinfo.org/): observations of other machines, not an NVIDIA support statement.

### External compute without a queue join

**Doc** ([`VK_NV_external_compute_queue` proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_external_compute_queue.html), an extension with NVIDIA contributors). §1, *Problem Statement*, describes the situation **without** the extension: a Vulkan application's external-API compute runs in "a separate execution context on the GPU" and "will not be able to execute simultaneously" with its Vulkan work. §§2–3 propose the extension to remove that limit by joining the external API to the Vulkan device's context. The quoted limit is not a statement about behavior with the extension in use.

**Inference.** For the stock case this is the most explicit statement found, and since it concerns a single application, moving from processes to threads should not by itself remove the boundary. The text covers Vulkan and does not name CUDA or OpenGL; applying it to CUDA plus GL is ours. A name screen of the NV entries in the [GL](https://registry.khronos.org/OpenGL/index_gl.php) and [EGL](https://registry.khronos.org/EGL/) registry indexes found no equivalent join. [`EGL_NV_cuda_event`](https://registry.khronos.org/EGL/extensions/NV/EGL_NV_cuda_event.txt) is synchronization and [`EGL_NV_context_priority_realtime`](https://registry.khronos.org/EGL/extensions/NV/EGL_NV_context_priority_realtime.txt) is priority.

### Vulkan CIG: advertised for Linux, not seen in reports

- **Doc:** NVIDIA's [Vulkan beta changelog](https://developer.nvidia.com/vulkan-driver) lists `VK_NV_external_compute_queue` under "October 3rd, 2025 - Windows 581.51, Linux 580.94.02", with no platform tag on the item.
- **Reports:** 2,108 reports [list the extension](https://vulkan.gpuinfo.org/listreports.php?extension=VK_NV_external_compute_queue&platform=all), all Windows; the [Linux filter](https://vulkan.gpuinfo.org/listreports.php?extension=VK_NV_external_compute_queue&platform=linux) returns **zero**, although the database holds Linux NVIDIA reports from 580.94, 580.95, 595, 610 and 620 drivers. Spot-checked Linux RTX reports from [580.94.17](https://vulkan.gpuinfo.org/displayreport.php?id=46440) and [620.85.02](https://vulkan.gpuinfo.org/displayreport.php?id=54016) omit it.
- **Unknown:** why changelog and reports disagree (GPU class, module flavor, window system, gating). No recent A100 Linux report was found. The [issue cited above](https://github.com/NVIDIA/open-gpu-kernel-modules/issues/989) leaves its "also checked with proprietary driver" box unticked, so it does not isolate the open module.
- **Doc, not Linux evidence:** NVIDIA's [NVIGI scheduling guide](https://github.com/NVIDIA-RTX/NVIGI-Core/blob/main/docs/GpuSchedulingForAI.md) lists CUDA with Vulkan graphics as supported from 580.88, but the [project's platform instructions](https://github.com/NVIDIA-RTX/NVIGI-Core/blob/main/README.md) cover Windows only.

**Decision input (Inference):** do not plan on Vulkan CIG, or a Zink-based route to it, on 580.95.05 unless a probe of the target shows both the extension and the CUDA attribute. Reports cannot decide what the target exposes.

### Constants and order of checks for driver 580 / CUDA 13.0

| Item | Value | Source |
| --- | --- | --- |
| `CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED` / `VULKAN_CIG_SUPPORTED` | 135 / 138 | [13.0 types](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html) |
| `CU_LIMIT_SHMEM_SIZE`, `CIG_ENABLED`, `CIG_SHMEM_FALLBACK_ENABLED` | 0x07, 0x08, 0x09 | same |
| `CIG_DATA_TYPE_D3D12_COMMAND_QUEUE` / `NV_BLOB` | 0x1 / 0x2 | [13.5 types](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html); confirm against the installed header |
| `..._D3D12_CIG_STREAMS_SUPPORTED` / `..._VULKAN_CIG_STREAMS_SUPPORTED` | 151 / 159 | 13.5 types. Neither is in [13.2](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/group__CUDA__TYPES.html); **do not expect CIG streams on R580** (Inference) |

The [12.6 types](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-driver-api/group__CUDA__TYPES.html) have 135 but not 138. With the `cuda/12.6.2` module used so far, newer headers or the numeric value are needed (Inference: the installed 580 driver answers the query; untested).

Stop at the first failure:

1. The selected NVIDIA physical device enumerates `VK_NV_external_compute_queue`, and `maxExternalQueues > 0`.
2. `cuDeviceGetAttribute(..., 138, dev)` returns success and nonzero for the UUID-matched device.
3. [`cuCtxCreate`](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__CTX.html) with `cigParams` (`NV_BLOB`) succeeds and limit `0x08` reads nonzero.
4. A trace or other discriminator still has to show overlap. None of 1–3 does.

### Overlooked paths

**`VK_NV_cuda_kernel_launch`: CUDA kernels dispatched by Vulkan.**

- **Doc** ([reference](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_cuda_kernel_launch.html), revision 2, provisional): uploads PTX and dispatches it from a Vulkan command buffer with `vkCmdCudaLaunchKernelNV`. NVIDIA recommends the native CUDA runtime for actual development, debugging and profiling.
- **Reports:** exposed by 60 of 74 Linux reports matching driver 580.95, unlike the external-queue extension.
- **Inference:** because the launch is recorded in a Vulkan command buffer, graphics and this kernel should not be separated by the CUDA/Vulkan context boundary; the reference does not say they execute simultaneously. It could give a **positive control** for the overlap discriminator using the same kernel source as E01. Vulkan still only permits overlap; it does not promise it.
- **Limit:** not PyTorch or the CUDA runtime, and not OpenGL. A100 availability is unknown. Enabling it needs the provisional (beta) headers.

**`VK_NV_compute_occupancy_priority`.** **Doc** ([reference](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_compute_occupancy_priority.html)): sets how Vulkan compute dispatches occupy GPU resources relative to other *simultaneously executing* work. **Reports:** no Linux 580.95 report has it; some 580.94 beta and most 595+ Linux reports do. It tunes sharing that already exists and does not join a CUDA context to GL.

**Render in CUDA instead of GL.** **Doc:** MuJoCo Warp has a [CUDA ray-tracing batch renderer](https://github.com/google-deepmind/mujoco_warp/blob/main/README.md), and nvdiffrast offers [`RasterizeCudaContext`](https://nvlabs.github.io/nvdiffrast/) beside its GL rasterizer. **Inference:** rendering and learner kernels would then be CUDA-to-CUDA, where streams (one context) or MPS (processes) document possible concurrency, without any graphics-context mechanism. This abandons the OpenGL target, is not a drop-in LIBERO renderer, changes pixels seen by the policy, and needs a user scope decision.
