# VUDA: what transfers to OpenGL?

**2026-12-29 · Source comparison, not a reproduction.** Bin Xu et al., arXiv:2605.01352 [v1, 2 May](https://arxiv.org/html/2605.01352v1) and [v2, 26 September](https://arxiv.org/html/2605.01352v2). Treat them as different designs, not cumulative implementation instructions. No VUDA artifact or scheduling behavior independently validated.

## Claims in the two papers

Both attribute default CUDA–Vulkan serialization on the graphics/compute engine to channels assigned to different timeslice groups (TSGs), even in one process. A common TSG enables scheduling together; eligibility is not itself proof of simultaneous execution. Both keep the initialized graphics side as host. The v2 introduction uses Vulkan as shorthand, but [§7.1](https://arxiv.org/html/2605.01352v2#S7.SS1) explicitly says **all experiments pair native Vulkan and CUDA**. Neither paper tests EGL/OpenGL or LIBERO.

| Question | [v1 §§3–5](https://arxiv.org/html/2605.01352v1#S3) | [v2 §§3–6](https://arxiv.org/html/2605.01352v2#S3) |
| --- | --- | --- |
| How is work joined? | Vulkan layer provisions spare queues. A selected CUDA stream is redirected to a forwarding channel and compute state initialized. Uses reverse-engineered, version-specific layouts. | User-space shim redirects reserved CUDA channels at creation into the graphics TSG. Reserve before CUDA context creation; selected streams can share. A daemon coordinates named cross-process attachment. |
| What happens to memory? | Grafts CUDA page-directory subtrees **into Vulkan**, propagating structural changes and invalidations. Relies on address layout and driver-side conflict handling. | Separate subcontexts retain **workload** page tables. Shared **control** buffers still require Vulkan mappings **in CUDA**. The authors warn of faults without them; their observed free address ranges are not an API guarantee. |
| Deployment and control | [§5](https://arxiv.org/html/2605.01352v1#S5) changes kernel UVM and resource manager, including access checks. No independent graphics quota mechanism. | [§6](https://arxiv.org/html/2605.01352v2#S6) reports no driver patch, but relies on internal driver behavior. Optional undocumented simultaneous-compute-and-graphics (SCG) controls select a mode and compute quota in texture processing clusters (TPCs). |
| What was compared? | [§6](https://arxiv.org/html/2605.01352v1#S6): RTX 4090 and RTX 6000 Pro; unmodified ManiSkill3 vs a system that also changes pipelining/batching. Up to 1.85× in rollout is not an isolated scheduling gain. | [§§7.1–7.3](https://arxiv.org/html/2605.01352v2#S7.SS1): Linux, RTX 4090 / A800-SXM4 / Jetson AGX Orin across studies. ManiSkill 3.0.1 on the first two: up to 1.62× for redirection vs **the same asynchronous** seeded random-action pipeline. Images lag by one step in both; no learning-quality test. |

[§5](https://arxiv.org/html/2605.01352v2#S5) separates default co-scheduling from an explicit TPC split: compute-only masks do not constrain graphics dispatch. Do not equate redirect-only with same-SM residency on every chip: [§7.1](https://arxiv.org/html/2605.01352v2#S7.SS1) calls out inter-SM default SCG on GA100. [§§7.2, 7.4, 8](https://arxiv.org/html/2605.01352v2#S7.SS2) report workload-dependent tradeoffs, latency misses even with redirection, and shared cache/bandwidth even with partitioning. A quota is neither a prerequisite for the first test nor full isolation.

## Decisions and open questions (our assessment)

1. **Keep the application insight, not the one-step lag.** [v1 §3.1](https://arxiv.org/html/2605.01352v1#S3.SS1) separates independent trajectories from dependent steps. In [RLinf](WORKLOAD.md) the useful CUDA partner is policy or learner work, not assumed GPU physics. Preserve per-trajectory observation/action dependencies. Establish independent runnable work before changing the scheduler.
2. **Start with [stock GL + CUDA](EXPERIMENT.md).** The [supported API review](SUPPORT.md) gives reason to expect time slicing but not an OpenGL-specific measurement. Do not introduce shared buffers or map barriers to answer a scheduling question.
3. **Do not deploy either VUDA design on OSC.** v1 conflicts with the driver boundary. v2 is the closer research lead, not a supported unprivileged recipe: §6 does not give a reproducible account of how an ordinary user establishes and maintains the §4.2 control mappings on a given stock driver. GL lacks the paper's explicit Vulkan device/queue setup. Graphics scheduling identity, control-state lifetime, early CUDA initialization, many simulator contexts, teardown on reset, and safe cross-process coordination are all unverified. Require a reviewable artifact, isolated authorized hardware, and explicit site and user approval before considering such work. Guest root on a future VM settles none of this.
4. **Lower-risk fallback hypothesis, not a native-driver result:** if the device supports [Vulkan CUDA in Graphics](SUPPORT.md), first try a direct Vulkan comparison. [Mesa Zink](https://docs.mesa3d.org/drivers/zink.html) can implement desktop GL over Vulkan. In principle it could preserve the application's GL calls while changing the backend. But [VK_NV_external_compute_queue](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_external_compute_queue.html) needs participation at creation of the renderer's actual Vulkan device and access to its queue; an unrelated sidecar device or merely installing Zink does not supply that. No working bridge established. Verify Linux capability, GL compatibility profile and pixel parity, context ownership and native framework stream use before investing. Compare translated GL with and without the mechanism, separately from NVIDIA GL. This would answer a different backend question.

## Addendum, 2026-12-29: redirection vs allocation, and keeping the GL API

Both HTML versions reread; Mesa source read at [26.3.3](https://gitlab.freedesktop.org/mesa/mesa/-/tree/mesa-26.3.3) (`fdf425f6`). Nothing was built or run. **Inference** marks our reading.

### Additions and corrections to the paper comparison

- **Decision 3 above overstates the GL gap for v2.** The need for application device/queue setup is v1's design. v2 has no Vulkan layer and provisions no Vulkan queues: it rewrites CUDA's subcontext and channel allocations to join a duplicated handle of the graphics TSG ([§4.2](https://arxiv.org/html/2605.01352v2#S4.SS2), [§6](https://arxiv.org/html/2605.01352v2#S6)). **Inference:** that hook is not inherently Vulkan-specific. Finding and keeping the right TSG under EGL/OpenGL is untested, and the decision not to deploy stands. §6 also does not describe how the §4.2 page-directory graft is performed.
- **No correctness result to inherit.** Neither version reports pixel or numerical parity between redirected and baseline runs, or a fault-containment or teardown test. v2 §7.4 says latency excludes "output validation" but reports no validation outcome. Neither HTML links an artifact.
- **Redirection (mechanism) and TPC quota (allocation) have different effects. Concurrency alone can lose.**
  - [v2 §7.2](https://arxiv.org/html/2605.01352v2#S7.SS2), saturating synthetic pair: time sharing leaves graphics 92% and CUDA 8% of solo; redirect-only raises CUDA 4.9x (vertex-bound) or 3.5x (fragment-bound) and drops graphics to 55% or 71%. **Our arithmetic**, assuming the 8% baseline applies to both scenes: the sum of solo-normalized rates is about 0.94 or 0.99, against 1.00 at baseline. That is redistribution, not aggregate gain. Quota-sweep median sums are 0.59-0.99 and 0.88-1.01.
  - [§7.4](https://arxiv.org/html/2605.01352v2#S7.SS4), Orin: deadline misses were 80.1% at baseline, 61.6% with tuned time slicing, **100% with redirect-only**, and 0% only with redirection plus a 4-of-8 TPC quota.
  - [§7.3](https://arxiv.org/html/2605.01352v2#S7.SS3): the 1.40-1.62x ManiSkill gains are redirect-only, so a quota is not always needed. They do not predict LIBERO.
  - **Consequence for E01:** judge overlap, aggregate throughput and each side's latency separately. Proven overlap is not a pass on performance.

### Keeping GL calls: Zink

A documented CUDA-in-Graphics (CIG) route needs, in order:

1. a `VkDevice` created with `VK_NV_external_compute_queue` and [`VkExternalComputeQueueDeviceCreateInfoNV`](https://docs.vulkan.org/refpages/latest/refpages/source/VkExternalComputeQueueDeviceCreateInfoNV.html);
2. an external queue whose [`preferredQueue`](https://docs.vulkan.org/refpages/latest/refpages/source/VkExternalComputeQueueCreateInfoNV.html) is the queue that receives graphics work (a "strong scheduling hint", not a guarantee);
3. its data blob passed to [`cuCtxCreate`](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html) `cigParams`, where `CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED` is true.

NVIDIA's [Vulkan beta driver notes](https://developer.nvidia.com/vulkan-driver) list the extension under a joint Windows / **Linux 580.94.02** heading (2025-10-03). That is not evidence of support on the Ascend production driver. Subsequent [E02 capability checks](PROGRESS.md) found neither the extension nor a positive CUDA attribute on the tested A100. Do not invest in Zink for CIG on this configuration. The following source analysis applies only if a future target passes the gates.

**Stock Zink does not participate:**

- It creates one queue per used family (first graphics family, plus a sparse family if separate), priority 0.0, and chains only features into device creation ([`zink_screen.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/gallium/drivers/zink/zink_screen.c#L2908)). Its [extension list](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/gallium/drivers/zink/zink_device_info.py) does not include the NV extension.
- Screens on one physical device share one `VkDevice` in a process, so the first creation must already reserve the external queue (same file, `get_device`).
- Submission is to that single queue under a lock, by default from a helper thread on multi-core hosts ([`zink_batch.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/gallium/drivers/zink/zink_batch.c#L646)). A GL call or flush returning on the CPU does not bound GPU execution.

Two candidate integrations use no private interface. Neither exists or has been tested:

| Route | Change | Main risk |
| --- | --- | --- |
| [Vulkan loader layer](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderLayerInterface.md) | Add extension and struct at `vkCreateDevice`, capture device and graphics queue, export the blob to the application | Depends on Zink internals (one device, one queue) that can change |
| Small Mesa patch | Same, inside `zink_create_logical_device`, plus an accessor | Maintaining a private Mesa build |

**Process boundary.** Both routes assume the CUDA context lives in the renderer process. We found no documented way to pass the blob across processes. [RLinf](WORKLOAD.md) renders in spawned simulator processes and runs policy CUDA in other workers, so stock topology does not fit. **Inference:** one CIG context takes one renderer's blob, so it cannot cover many simulator processes at once. Its CUDA work must also stay in that non-primary context. A framework that switches to the primary context would silently leave the CIG route. CIG also limits shared memory and excludes SM-affinity parameters and core dumps.

**Correctness and compatibility gates before any scheduling result:**

- **Different renderer.** MuJoCo's `mjr` needs [desktop GL 1.5 compatibility with FBO/VBO extensions](https://mujoco.readthedocs.io/en/stable/programming/rendering.html#using-opengl). Compare every observation type with NVIDIA GL: RGB and depth within a stated tolerance, segmentation IDs exactly. Zink's [requirements page](https://docs.mesa3d.org/drivers/zink.html) warns that missing features can cause rendering errors or crashes.
- **Device selection.** Mesa EGL must replace NVIDIA's vendor library. Its device platform needs an accessible DRM render node and matches it to a Vulkan device; with a single unmatched Vulkan device Zink [takes it anyway](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/gallium/drivers/zink/zink_screen.c#L1839). Assert `GL_RENDERER` is Zink on the intended NVIDIA GPU, so a software renderer cannot pass. Mesa's [EGL device order](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/egl/main/egldevice.c#L487) may differ from NVIDIA's, so revalidate the indices [robosuite 1.4.1](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.1/robosuite/renderers/context/egl_context.py) selects.
- **Interop.** **Inference:** `cuGraphicsGL*` registration expects an NVIDIA GL context and should not be assumed to work under Zink. The portable route is Vulkan-allocated external memory and semaphores imported by CUDA and GL (see SUPPORT §2). The reference host-readback path needs neither for a first overlap test.
- **Synchronization.** The [extension](https://github.com/KhronosGroup/Vulkan-Docs/blob/a90b847417076ab675abc2cbb582a930a6d5f770/appendices/VK_NV_external_compute_queue.adoc) adds no ordering: use external semaphores for dependencies, drain the external queue through CUDA (`vkDeviceWaitIdle` does not), and destroy it before the device.

### Other ways to keep the API

- [ANGLE](https://github.com/google/angle/blob/5b53df1c5118be676d3a0b413508c4d2a9eb8de9/README.md) translates OpenGL **ES** to Vulkan, not the desktop compatibility GL `mjr` uses.
- MuJoCo's [Filament `mjr` compatibility build](https://mujoco.readthedocs.io/en/stable/programming/rendering.html) keeps `mjr` calls, not GL calls or pixels. We did not establish that it selects Vulkan, exposes its device for CIG, or fits LIBERO's pinned MuJoCo.
- We found no documented CIG handoff from NVIDIA's own GL; importing Vulkan memory into GL shares data, not a queue.

**Assessment.** Zink is the only candidate we found that keeps desktop GL calls and gives a public Vulkan hook. It is a plausible same-process research probe, not a drop-in RLinf route. Cheapest rejection order: query the driver's extension and CUDA's CIG attribute; check Zink renders on the target with image parity; only then prototype queue participation and measure overlap against native Vulkan and stock NVIDIA GL. A Mesa build or layer install needs approval.
