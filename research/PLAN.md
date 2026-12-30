# Research statement and plan

## Original statement and provenance

On 2026-12-29, the user described the goal as enabling graphics and compute workloads on the same GPU using spatial sharing—specifically rendering and CUDA kernels—for robot-learning model training. The initial target is to make LIBERO/RLinf run CUDA kernels and OpenGL rendering in parallel on the same GPU with real spatial sharing rather than time slicing. The longer-term goal is a general-purpose CUDA and OpenGL/Vulkan solution. A cleaner mechanism is preferred, but undocumented APIs and other hacks are acceptable if needed.

The user identified [VUDA v1](https://arxiv.org/html/2605.01352v1) and [VUDA v2](https://arxiv.org/html/2605.01352v2) as relevant CUDA/Vulkan work. These are research leads, not evidence that their techniques work for OpenGL or the target workload.

## Scope and success criteria

- **Initial question:** Can the target workload execute native CUDA computation and OpenGL rendering simultaneously on one GPU, with correctness preserved?
- **First milestone:** demonstrate GPU-side overlap in a minimal representative workload; compare against the same asynchronous workload without the proposed sharing mechanism and verify outputs. CPU-side asynchronous submission alone is not sufficient evidence of GPU overlap.
- **Later milestones:** integrate with LIBERO/RLinf, evaluate end-to-end training throughput and correctness, then assess generalization to other workloads and graphics APIs. Investigate explicit resource partitioning separately from concurrency.
- [E01](EXPERIMENT.md) proposes correctness checks and evidence thresholds for the minimal test. Actual deployed versions, GPU/driver support and performance targets remain open. Simultaneous execution does not by itself establish improved throughput or isolation.

## Approaches and direction

The agreed direction is **OpenGL-first**: investigate the actual rendering and process boundaries and supported mechanisms, then consider undocumented or VUDA-style techniques if necessary. A Vulkan-first reproduction is an alternative with closer alignment to the papers but less direct coverage of the initial OpenGL target. The user selected OSC as the initial environment until the RTX VM is available. Ascend supports the standalone rendering path tested below; simulator integration remains unverified.

## Planned milestones

Progress and approval gates are tracked in [STATUS.md](STATUS.md).

1. Establish the available OSC environment and constraints, then map the LIBERO/RLinf workload and its rendering path. Evidence: configuration and versioned upstream sources. If the environment cannot support the required work, document the limitation rather than claiming a negative research result.
2. Compare supported and lower-level mechanisms, including relevant VUDA approaches, against OpenGL, process boundaries, portability, safety, and administrative constraints. Evidence: primary sources and explicit feasibility gaps.
3. Design and, with appropriate authorization and resources, run a minimal overlap/correctness study. Record reproducible conditions and negative or inconclusive results.
4. Integrate a viable mechanism into the target workload and measure correctness and end-to-end performance against a comparable baseline.
5. Evaluate broader APIs and resource allocation only after initial evidence supports the direction.

## Risks and decisions

Unknowns include GPU graphics support, driver behavior and version sensitivity, virtualization, process boundaries, timing instrumentation, synchronization and memory correctness, and the consequences of unsupported mechanisms. OSC offers no root or driver changes according to the user; RTX VM guest access does not establish host-level control. Revisit the approach when evidence or environment constraints warrant it. No experiments, installations, driver changes, or remote sharing are authorized by this plan alone.

## Feasibility decisions — 2026-12-29

The user resumed the investigation after workspace setup and requested source review, OSC feasibility and an experiment proposal. Recommendations below are not authorization to run the study.

- Use [RLinf v0.4 LIBERO π0 PPO](WORKLOAD.md) as a reference, not a presumed installation. Reduce to two processes before changing the simulator. Preserve observation age; seek independent trajectories or learner work rather than overlapping dependent steps.
- Check [OSC policy](OSC.md) against [login evidence](ACCESS.md). Prefer one full Ascend GPU for the initial EGL smoke test; use Cardinal as an alternative or for its separate measurement candidate. Do not infer graphics from the GPU model.
- Start with ordinary asynchronous submissions. [Supported interfaces](SUPPORT.md) do not establish a direct GL scheduling mechanism. [VUDA comparison](VUDA.md) explains why neither design is an OSC deployment plan and why a Vulkan-backed GL route would be a separate comparison.
- [E01](EXPERIMENT.md) distinguishes a baseline observation from a controlled mechanism comparison. The latter requires a viable and approved candidate.
- [A02](PREFLIGHT.md) completed the separately authorized Ascend device and output checks. Continue with device EGL rather than a visualization desktop. Check whether isolated work is observable before attempting overlap; a successful draw on a matching GPU does not establish concurrency.
- [A03](PROFILING.md) recorded the CUDA kernel but no GPU workload ranges for two correct offscreen GL variants. Qualify GL timing and address counter and trace-scope blockers before running the overlap comparison. Missing measurement data cannot falsify co-execution.
- [A04](TIMING.md) established GL-local elapsed timing. Longer offscreen batches produced Nsight ranges, but every range ended at readback. Separate the draw from readback before using these ranges for screening; GL-local timers alone cannot rule out time slicing.
- [E01a/b](BASELINE.md) deferred validation until both workers finished and measured stock async against serial controls. Keep this baseline. Treat the slower completion and intersecting GPU ranges as observations, not proof of scheduling behavior. Prioritize a way to distinguish preemption before investing in application integration.

## Progress and mechanism decision — 2026-12-29

The user authorized continuing the experiments with bounded routine GPU jobs. [E02](PROGRESS.md) chose a sampled, low-occupancy CUDA chain over changing host topology or repeating failed counter collection. It distinguished checkpoint progress from timestamp envelopes in two CUDA controls and found coarse, dose-dependent gaps with native GL. It did **not** establish scheduler exclusivity. Preserve both [E01](BASELINE.md) and E02: different CUDA workloads, release protocols and questions.

- **Next measurement:** obtain a second, GL-side measure of productive work. First qualify the fragment clock's scope and rate; the advertised local clock cannot be presumed comparable to CUDA. A release-phase sweep can separately challenge the ~2 ms cadence but cannot certify sharing. Do not use system-wide collection to fill the gap without site clearance.
- **Mechanism:** [the two Vulkan CIG gates](SUPPORT.md) failed on the tested device. Recheck on a different authorized stack before considering [Zink](VUDA.md); no Mesa build is warranted here for CIG. Vulkan-recorded CUDA kernels are a possible *separate* control, not a route for unmodified framework streams. VUDA v2 is conceptually less tied to Vulkan queue provisioning than v1, but still lacks an approved implementation path. Keep native OpenGL as the target.
- **Comparison gate:** an enabled candidate still needs two-sided execution evidence, exact output checks and its own matched async reference. Measure placement, per-side latency, aggregate performance and eventually learning outcomes separately.

## Next direction after E03–E05

2026-12-29. One comparator milestone is closed; this supersedes the "Next measurement" item above. [E03](QUEUE.md#outcomes) was inconclusive despite working dispatch. [E04](LAUNCH.md#outcomes) found a candidate contrast in all five pairs: PTX embedded in the Vulkan device compresses, CUDA from its own context does not. [E05](BURSTS.md#outcomes) turnover passed even when forced serial, so it is not concurrency evidence; only embedded compressed. This is not proof of simultaneous issue or of context causation, and not a native-GL result.

1. **Supported native scheduling-domain path first.** Keep E04's embedded arm as the positive comparison a candidate has to approach with native CUDA.
2. **Gate on a new environment.** On an authorized EPFL environment: confirm permission and whether the GPU is passed through or virtualized, then check the [CIG attribute and external compute queue](SUPPORT.md) together. Access to the RTX VM is pending.
3. **Translated OpenGL is its own gate.** A Vulkan CIG result does not carry to GL through [Zink](VUDA.md); check rendering correctness and participation separately. Native NVIDIA GL stays the target.
4. **Not on this evidence:** unapproved VUDA-style work, reruns of the stock cadence studies, or LIBERO/RLinf integration.

## Next direction after E09–E09c

2026-12-30. [E09](PRESSURE.md) produced candidate compression in 10/18 cells, criterion not met in 5, mixed in 1 and inconclusive in 2. For readback-path comparisons, 9/12 were not material and 3/12 inconclusive; no material improvement was found. [E09b](PRESSURE.md) and [E09c](PRESSURE.md) both left the 256-wide reservation question inconclusive. Their ready-time ratios were descriptive (0.832–0.864 and 0.817–0.845); neither establishes a reservation effect. These are Vulkan proxy results, not native GL or CUDA results. No measured occupancy, SM co-residency, or necessity of partitioning is established.

1. **Next decision — test reservation dose at width 256.** Preregister a separate fixed-work estimand and compare reservation doses within randomized pairs, with an independent check that the reservation actually changes residency. Keep this estimand separate from the earlier absolute-target outcome; do not reinterpret or pool the prior studies.
2. **Retain the native EPFL gates.** Confirm permission and whether the GPU is passed through or virtualized, then check the CUDA-in-Graphics attribute and external compute queue together before building or making a native scheduling claim. Native OpenGL remains the target and is not established by Vulkan results.
3. **No LIBERO/RLinf integration yet.** Do not infer partitioning or its necessity from these timing patterns; no external contact or unsupported driver work without approval.

## Next direction after E10

2026-12-30. This supersedes item 1 above; items 2 and 3 stand. [E10](DOSE-RESULTS.md) is Inconclusive: an order-effect gate failed in each job, and no dual-specific verdict is given. Descriptively, the 49152-byte request moved dual time from a penalty over serial to about parity, which is not useful compression. No more dose tuning.

1. **E11 (planned, not yet preregistered or run): does the compute-only-route contrast transfer across clients?** One process, matched 2×2: native EGL OpenGL versus Vulkan graphics, crossed with native CUDA versus embedded compute-only Vulkan PTX. Vulkan graphics with embedded PTX is the positive arm. Light [E07](DOMAIN.md)-style chains; solo, serial and both dual submission orders; device UUID gates and output checks in every cell.
2. **What E11 cannot show.** It stress-tests transfer across client APIs. It does not isolate a driver cause or prove spatial sharing. A single-process design is a different question from [E01](BASELINE.md)'s two separate processes, which remain the reference for RLinf's process split.

## Next direction after E11

2026-12-30. This supersedes item 1 above; the EPFL gates and the no-integration gate stand. [E11](BRIDGE-RESULTS.md) is **No transfer under test**: the Vulkan contrast reproduced, and neither route compressed beside native GL. That is no proof of exclusion. GL-specific factors and the separate device/context boundary are confounded.

1. **E12 (since run; [results](SPLIT-RESULTS.md)): does a logical-device split alone remove the compression?** Shared versus split Vulkan logical devices on the same matched physical GPU, launching the same compute-only PTX. The shared arrangement (E11 cell A) is the positive control; a second control runs it beside an idle EGL context. Losing compression when split would implicate the device/context boundary; keeping it would point toward GL-specific factors or an active second client. Neither outcome proves a driver cause.
2. **No repeat GL tuning** of the E11 workload to obtain a contrast.
3. **Retain the native EPFL gates.** Confirm permission and whether the GPU is passed through or virtualized, then check the CUDA-in-Graphics attribute and external compute queue together before building or making a native scheduling claim.

## Next direction after E12

2026-12-30. This supersedes item 1 above; items 2 and 3 stand. [E12](SPLIT-RESULTS.md) is **Split-associated loss**: the contrast held with one Vulkan device and with an idle second one, and was lost when the PTX was submitted on the second device. The frozen independent reducer said Inconclusive until a disclosed post-collection correction. The loss is not attributed to a context, channel or scheduling cause.

**E13 (gate 1 since run, gate 2 not established; [results](ZINK-RESULTS.md)): feasibility gate only.** Can an application-owned renderer that keeps desktop GL calls, translated by [Mesa Zink](VUDA.md#keeping-gl-calls-zink), run on matching hardware EGL, and can embedded PTX be given a compute-only queue on **that same** `VkDevice`? Translated GL is a different backend. A pass would not be native CUDA/OpenGL sharing, would not cover unmodified CUDA or PyTorch streams, and measures no overlap. This route does not use CUDA in Graphics, whose gates [stay negative here](SUPPORT.md) and are unchanged.

Gates in order; the first failure ends E13 and is recorded. No system or driver hooks or changes at any step.

1. **Capability discovery, read-only, nothing installed.** In an allocation: whether a `/dev/dri/renderD*` node for the allocated GPU exists and is accessible, and which Mesa EGL and Zink libraries the system or modules already provide. Mesa 26.3.3's [surfaceless](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/egl/drivers/dri2/platform_surfaceless.c#L380) and [device](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/egl/drivers/dri2/platform_device.c#L333) EGL platforms need a DRM device for hardware. [Inference] Without a usable render node there is no headless hardware Zink through these paths; software fallback is not a substitute, as [Zink then picks a CPU device](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/gallium/drivers/zink/zink_screen.c#L1839). Node presence on OSC is [unknown](OSC.md). The compute-only family and `VK_NV_cuda_kernel_launch` were already exercised there ([E07](DOMAIN.md#e07-only-the-compute-only-route-compresses)).
2. **Hardware translated GL.** A private user-space Mesa, if needed, requires approval first. In the application's own EGL context, `GL_RENDERER` names Zink on the NVIDIA GPU, its device UUID equals the CUDA-gated one, and rendered output is checked. [Zink requirements](https://docs.mesa3d.org/drivers/zink.html).
3. **Same-device compute-only queue.** No public way was found to obtain or adopt Zink's `VkDevice` from GL or EGL. Stock Zink [creates one graphics queue (plus a sparse queue if separate) with its own extension list](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.3.3/src/gallium/drivers/zink/zink_screen.c#L2908). The extension, the `cudaKernelLaunch` feature and a compute-only queue must be added at `vkCreateDevice`, by a process-local explicit [Vulkan loader layer](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderLayerInterface.md) or a small private Mesa patch; either depends on Zink internals and needs approval. Pass: both sides enabled on one device, known-answer PTX and GL outputs exact. [Extension reference](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_cuda_kernel_launch.html).

Only after all three pass, preregister a separate overlap study with a native-Vulkan positive control in the same job, output parity with NVIDIA GL, and `C`/`Q` thresholds. Zink batching, barriers and its flush thread may hide any contrast. No LIBERO/RLinf integration. The EPFL gates remain independent of E13.

## Next direction after E13r and E14

2026-12-30. This supersedes the E13 sequence above; the EPFL gates and the no-integration gate stand. [E13a](ZINK-RESULTS.md) is Inconclusive, E13r discovery passed, and E13b stopped at Vulkan instance creation before any EGL call. [E14](INSTANCE-RESULTS.md) is `selector-associated-loss`: with the NVIDIA-only ICD list, a Mesa-only EGL vendor selector was associated with `vkCreateInstance` `-9`. The cause is unproven. Every successful arm enumerated two NVIDIA devices in a one-GPU allocation, so the exactly-one-device gate was met in 0/24 arms. No Zink attempt and no further GPU run follow from this.

Gate 1's statement that the device EGL platform needs a DRM device for hardware is [too strong](ZINK-RESULTS.md#source-correction-drm-is-not-required-on-every-headless-path): upstream Mesa 24.2.8 also reaches Zink through the software-labelled `EGLDevice`, taking the first Vulkan device.

**E15 (since done, reading only; [results](SELECTION.md), [next direction](#next-direction-after-e15)).** The question as planned: can an application-owned renderer be guaranteed to fail **before any `VkDevice` is created** unless Zink would select the assigned GPU?

1. **Prefer a controlled environment:** dedicated, or with a single NVIDIA device visible to Vulkan. This needs no weaker gate. Obtaining one, or asking the site why a second device enumerates, needs approval; no contact or monitoring, cgroup or system change is made.
2. **Source-level fail-closed, not ambient selectors.** Examine the DRM device path, where the assigned render node's fd is matched against Vulkan DRM properties and [no match leaves no device](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1701-1745). The path is **not** fail-closed as a whole until every fallback is vetoed: `eglInitialize` [retries in software](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/eglapi.c#L699-716), and the software-device, default-display and surfaceless routes can end at the [first Vulkan device](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1743-1757). A GL UUID check comes after `VkDevice` creation and is secondary only.
3. **Caveats.** This is upstream source reading; RHEL downstream patches are unchecked and nothing has run. Selection is not isolation: the ICD still enumerates both devices. `VK_LOADER_DEVICE_SELECT` is ignored when its device is not found and cannot tell identical GPUs apart, and a requested layer that is missing [does not stop instance creation](https://github.com/KhronosGroup/Vulkan-Loader/blob/v1.4.304/loader/loader_environment.c#L451). Any layer or Mesa patch needs approval.
4. **Not permitted by this plan:** relaxing E13b's device gate, running on an allocation with ambiguous selection, or revising a frozen record. A different gate would be a new, reviewed and approved preregistration.

## Next direction after E15

2026-12-30. This supersedes items 1 and 2 above; items 3's approval rule and 4 stand, as do the EPFL and no-integration gates. [E15](SELECTION.md): **no demonstrated guarantee on Ascend**, which is not proof of wrong GPU access.

**Correction to item 2:** an `eglInitialize` software retry is not by itself a first-device fallback. On the assigned Mesa DRM device with override `zink` and no software variables, the retry reopens the primary node and stays DRM-matched, or fails. First-device selection belongs to separate no-fd paths ([details](SELECTION.md#correction-to-the-planned-e15-wording)).

1. **Preferred:** obtain the user's permission to ask OSC whether it can provide one assigned GPU as the only one visible throughout Vulkan initialization, and matching downstream source provenance. No contact yet. Still require no alternate ICD, CPU device or other path, the existing single-device gate, and a separate new proposal and approval.
2. **Backup, design only:** a private Zink final veto before `CreateDevice`, including the compute-only queue, extension and feature on the same device. Separate approval. An optional layer does not mediate creation.
3. **Native objective:** unchanged. [Vulkan CUDA-in-Graphics](SELECTION.md#native-objective-retained) remains a gated candidate beside Vulkan graphics, with no Linux or framework guarantee and no native-GL result.

## E16: private Zink gate, offline

2026-12-30. The user forbids OSC contact and approved private Mesa/Zink development with offline CPU testing only. This supersedes item 1 above and takes up item 2 in that limited form. No GPU run, gate change or queue integration is approved; other limits above stand.

[E16](PRIVATE-ZINK.md): a final singleton veto before Zink's `vkCreateDevice`, with fallbacks removed. CPU tests against fake dispatch and a compile-only Linux arm64 build pass. It does not establish loaded-library identity, global mediation or runtime behavior. Using it would need the [trust criteria](PRIVATE-ZINK.md#trust-model-and-acceptance-criteria-for-any-later-use) and a new approved proposal.

**Next, offline:** loader and vendor provenance before initialization, then synthetic adapter and negative testing. No GPU permission follows.

## E17: offline provenance and initialization failures

2026-12-30. This takes up E16's offline next step; the limits above stand. [E17](OFFLINE-ZINK.md) passed: the actual E16 libraries can be identified as mapped before display initialization by a test probe, and a separate synthetic rebuild refused in 38/38 cases, three of which made one failing fake `vkCreateDevice` call. This is snapshot provenance, not mediation, with fake DRM and Vulkan and no successful initialization. It does not explain E14 or meet the remaining [trust criteria](PRIVATE-ZINK.md#trust-model-and-acceptance-criteria-for-any-later-use).

**Next, proposed; needs separate approval:** offline only, negotiate a compute-only queue, extension and feature on the same logical device and check them synthetically at the `vkCreateDevice` boundary. No GPU, gate relaxation or live authorization. It is a translated-GL/Vulkan PTX route, not native CUDA.

## E18: offline queue request

2026-12-30. This takes up E17's offline next step, approved by the user; the limits above stand. [E18](QUEUE-ZINK.md) passed: an opt-in request for a compute-only queue, the CUDA-launch extension and its feature reaches the fake `vkCreateDevice` boundary on Zink's device with E16's gate unchanged, and unsupported requests make no creation call. Fake creation always fails.

**Next, proposed; needs separate approval:** a separate offline positive-device ownership test. A fake successful creation carries one logical device through queue retrieval and device-specific resolution of the CUDA commands, checking that each comes from that same device. No real PTX, driver or GPU, and no live authorization.

## E19: offline device ownership

2026-12-30. This takes up E18's proposed step, approved by the user for offline work only. [E19](OWNER-ZINK.md) passed its synthetic checks: one fake device carried queue retrieval and resolution of five CUDA-launch commands, incomplete results were refused, and the device was destroyed before the instance. No command was called and no EGL initialization succeeded. This supersedes the E18 next step.

**Next, recommendation only:** stop adding synthetic driver-success coverage for now. Prioritize readiness for a controlled GPU that is the only one visible, and a separate CPU-run, instance-level preflight proposal (no `VkDevice`, CUDA context or submission) checking both CIG prerequisites, the CUDA Vulkan CIG attribute and `VK_NV_external_compute_queue`, and the strict device gates before hardware. It needs approval; no permission is granted, with no OSC contact and no GPU use.

## E20: controlled-host preflight proposal

2026-12-30. This takes up E19's proposal step as a desk review only. [E20](E20.md) is not authorized, implemented, frozen or run. Its decision is C: no suitable authorized host is confirmed. It prioritizes discriminating platform capability over further synthetic tests.

**Access update (2026-12-30):** unprivileged OSC hardware use, without root, is now broadly approved. This supersedes the earlier OSC access and GPU bans recorded above; outreach to OSC staff remains unauthorized. It does not by itself satisfy E20's host gates.

The [A05 scheduler review](ACCESS.md) found 296 configured A100 nodes with 2–4 GPUs each and no singleton in Slurm metadata. A test-only request was not submitted as a job, and no GPU ran. An exclusive allocation does not reduce the GPU count. E20 stays at decision C, with no driver work on these hosts.

**Next input:** an attestation for an existing Linux host with exactly one NVIDIA A100, bare metal preferred or full passthrough (conditional), with no identifiers in records and no provisioning or spending. The unchanged [E16](PRIVATE-ZINK.md) gate requires the A100 name, so an RTX GPU is not eligible. Alternative: propose a separate native CIG survey on another SKU; it would not qualify the renderer. For E20, owner authorization, isolation and a frozen loader closure still come before any driver load, and a later renderer recheck needs its own approval.

## E21: all-assigned multi-GPU successor, design only

2026-12-30. [E21](E21.md) is a separate design, not a change to E16 or an implementation of E20. E16, E20 and E13b stay frozen; E20 stays at decision C. It considers only a host with exactly two A100s, both assigned to the live job, step and task, and requires that set to match an independently trusted complete inventory before any library constructor runs. Count equality, visibility, an exclusive flag or cgroups do not show this. Subset allocations are rejected with no exceptions; an isolated singleton belongs only to E20. No host is qualified, and nothing is implemented or run.

**Next evidence, before passive validation is considered:** a pre-existing trusted full inventory with its mapping to the allocation, and loader guarantees. Do not book a full node merely to confirm counts. Standing unprivileged OSC approval (no root) is unchanged; it does not satisfy these gates, and OSC staff outreach remains unauthorized.

## Next direction after A06

2026-12-30. This supersedes the E20 and E21 next inputs above; their gates are unchanged. [A06](A06.md) identified no E21-qualified evidence source, which does not prove none exists. **E21 is parked at stage 0** unless an existing owner-attested mechanism is identified. A `2gpus` feature names a configured count, not physical inventory. No further scheduler count probes or jobs for this question.

1. **Prioritize existing information:** an independent trusted full inventory with its allocation mapping, or details of a single-A100 host (E20, still decision C).
2. **Separately, an EPFL native CIG survey** needs host details (GPU model, driver, passthrough or virtualization), not renderer eligibility. Access is not assumed; permission and the native gates still apply.

Standing unprivileged OSC approval (no root) is unchanged. No outreach is authorized.
