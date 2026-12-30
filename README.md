# GPU-Graphics-Compute-Sharing

Investigating how graphics rendering and compute workloads can share a GPU spatially, so they execute simultaneously and efficiently without compromising correctness.

The target remains native CUDA computation alongside OpenGL rendering in LIBERO/RLinf for robot learning; the longer-term goal includes Vulkan. E09's balanced-pressure Vulkan proxy study produced candidate compression in 10/18 cells, did not meet its criterion in 5, was mixed in 1, and was inconclusive in 2. These are timing results, not proof of native OpenGL/CUDA overlap, SM co-residency, or partitioning ([E09](research/PRESSURE.md)).

E10 then tested a 48 KiB per-block shared-memory request at fixed work in two jobs. It was **inconclusive** (an order-effect gate failed in each). Descriptively it brought dual execution from 8–17% slower than serial to about serial time, which is not demonstrated useful compression ([E10](research/DOSE-RESULTS.md)).

Moving readback did not yield a material path improvement in eligible comparisons (9/12 were not material; 3 were inconclusive). E09b and E09c reservation comparisons at width 256 showed descriptive ready-time ratios of 0.832–0.864 and 0.817–0.845, respectively, but both were inconclusive due to baseline eligibility. Occupancy and the necessity of partitioning were not measured or established.

Planned next (E11, not yet run): a single-process matched comparison of native OpenGL or Vulkan graphics with native CUDA or embedded compute-only Vulkan PTX, to test whether the earlier compute-only-route contrast transfers across client APIs. In parallel, preserve the EPFL native-path gates: confirm permission and GPU pass-through, then check the CUDA-in-Graphics attribute and external compute queue before any build or claim about native CUDA. Native OpenGL remains unproven.

- [Current state and handoff](research/STATUS.md)
- [Research statement and plan](research/PLAN.md)
- [Working instructions](AGENTS.md)
- [E09/E09b/E09c protocol and results](research/PRESSURE.md)
- [E10 protocol](research/DOSE.md) and [results](research/DOSE-RESULTS.md)
- [Earlier native-GL baseline](research/BASELINE.md)
