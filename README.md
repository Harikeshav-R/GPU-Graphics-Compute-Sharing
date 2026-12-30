# GPU-Graphics-Compute-Sharing

Investigating how graphics rendering and compute workloads can share a GPU spatially, so they execute simultaneously and efficiently without compromising correctness.

The target remains native CUDA computation alongside OpenGL rendering in LIBERO/RLinf for robot learning; the longer-term goal includes Vulkan. E09's balanced-pressure Vulkan proxy study produced candidate compression in 10/18 cells, did not meet its criterion in 5, was mixed in 1, and was inconclusive in 2. These are timing results, not proof of native OpenGL/CUDA overlap, SM co-residency, or partitioning ([E09](research/PRESSURE.md)).

E10 then tested a 48 KiB per-block shared-memory request at fixed work in two jobs. It was **inconclusive** (an order-effect gate failed in each). Descriptively it brought dual execution from 8–17% slower than serial to about serial time, which is not demonstrated useful compression ([E10](research/DOSE-RESULTS.md)).

Moving readback did not yield a material path improvement in eligible comparisons (9/12 were not material; 3 were inconclusive). E09b and E09c reservation comparisons at width 256 showed descriptive ready-time ratios of 0.832–0.864 and 0.817–0.845, respectively, but both were inconclusive due to baseline eligibility. Occupancy and the necessity of partitioning were not measured or established.

E11 tested whether the earlier compute-only-route contrast transfers to a native OpenGL client. The verdict is **no transfer under test**: the contrast reproduced beside Vulkan graphics, while beside OpenGL neither embedded PTX nor native CUDA compressed. This does not prove the two exclude each other, and it identifies no cause ([E11](research/BRIDGE-RESULTS.md)).

E12 split the two Vulkan queues across two logical devices on the same GPU. The verdict is **split-associated loss**: the contrast held with one device and with an idle second device, and was lost when the compute-only PTX ran on the second one. The frozen independent reducer returned inconclusive because of an extra log-order restriction; the verdict includes a disclosed post-collection correction. It identifies no cause and says nothing about native OpenGL ([E12](research/SPLIT-RESULTS.md)).

E13 began a feasibility gate for Zink-translated desktop GL, which is not native CUDA/OpenGL. No translated frame has been drawn: the first discovery was inconclusive, a repeat on system libraries passed, and the hardware gate then stopped at Vulkan instance creation ([E13 results](research/ZINK-RESULTS.md)). E14 found **selector-associated loss**: restricting EGL vendors to Mesa was associated with the Vulkan failure, without proving its cause. Its successful arms listed two NVIDIA devices in a one-GPU allocation, so the single-device gate was never met ([E14](research/INSTANCE-RESULTS.md)).

E15, a source review without a GPU run, found **no demonstrated guarantee on Ascend** that device selection fails before a Vulkan device is created on anything but the assigned GPU. This is not evidence of wrong GPU access ([E15](research/SELECTION.md)). E16 adds a private Zink veto before device creation: it compiles for Linux arm64 and its gate passes synthetic CPU tests, but no patched library was loaded, so it gives no runtime assurance ([E16](research/PRIVATE-ZINK.md)). E17 then checked, CPU only, that the actual E16 libraries are the mapped ones before initialization in a test probe, and that a separate synthetic DRM/Vulkan rebuild refuses in all 38 failure cases. It is not mediation, initialization never succeeded and no GPU ran ([E17](research/OFFLINE-ZINK.md)). E18 then added an opt-in request for a compute-only CUDA-launch queue on Zink's device and checked it, CPU only, at a fake device-creation boundary that always fails: no device was created and no queue retrieved by the integrated build ([E18](research/QUEUE-ZINK.md)). E19 let a fake creation succeed, retrieved queues and resolved, without calling, five CUDA-launch commands on that one invented device, then tore it down through an artificial calibrated-time failure; it is synthetic ownership only, with no successful EGL, driver or GPU ([E19](research/OWNER-ZINK.md)). [E20](research/E20.md) is a desk review and proposal for a live preflight on a controlled single-GPU host: not authorized, implemented, frozen or run, with no confirmed suitable authorized host. Unprivileged OSC hardware use has since been broadly approved (no root; contacting OSC staff is not). The [A05 scheduler review](research/ACCESS.md) found 296 configured A100 nodes with 2–4 GPUs each and no single-GPU node in Slurm metadata; only a test-only request was made, nothing was submitted and no GPU ran. An exclusive allocation does not reduce the GPU count, so E20 keeps decision C and no driver work is planned on those hosts. The next input is an attestation for an existing Linux host with exactly one A100, bare metal or full passthrough (RTX is not eligible). Alternatively, a separate native CUDA-in-Graphics survey could be proposed on another GPU model; it would not qualify the renderer. Separately, preserve the EPFL native-path gates: confirm permission and GPU pass-through, then check the CUDA-in-Graphics attribute and external compute queue before any build or claim about native CUDA. Native OpenGL remains unproven.

[A06](research/A06.md) then identified no evidence source that meets E21 (not proof none exists), so E21 is parked at stage 0 unless an existing owner-attested mechanism is identified. The next step is to obtain an existing independent GPU inventory or single-A100 host details. A separate EPFL native CUDA-in-Graphics survey would need host details, not renderer eligibility; EPFL access is not assumed.

[E21](research/E21.md) is a design-only successor for hosts with exactly two A100s, both assigned to the job, step and task, with no subset exceptions (an isolated singleton is only E20). It changes neither E16 nor E20, which stays at decision C. No host is qualified. Before even a passive validation is considered, it needs a pre-existing trusted full GPU inventory, its mapping to the allocation, and loader guarantees.

- [Current state and handoff](research/STATUS.md)
- [Research statement and plan](research/PLAN.md)
- [Working instructions](AGENTS.md)
- [E09/E09b/E09c protocol and results](research/PRESSURE.md)
- [E10 protocol](research/DOSE.md) and [results](research/DOSE-RESULTS.md)
- [E11 preregistration](research/BRIDGE.md) and [results](research/BRIDGE-RESULTS.md)
- [E12 preregistration](research/SPLIT.md) and [results](research/SPLIT-RESULTS.md)
- [E13a](research/ZINK.md) and [E13r/E13b](research/TRANSLATED.md) preregistrations, [results](research/ZINK-RESULTS.md)
- [E14 preregistration](research/INSTANCE.md) and [results](research/INSTANCE-RESULTS.md)
- [E15 device-selection source review](research/SELECTION.md)
- [E16 private Zink gate](research/PRIVATE-ZINK.md)
- [E17 offline provenance and initialization failures](research/OFFLINE-ZINK.md)
- [E18 offline queue request](research/QUEUE-ZINK.md)
- [E19 offline device ownership and teardown](research/OWNER-ZINK.md)
- [E20 controlled-host preflight: desk review, not run](research/E20.md)
- [E21 all-assigned multi-GPU successor: design only](research/E21.md)
- [A06 inventory-evidence review](research/A06.md)
- [Earlier native-GL baseline](research/BASELINE.md)
