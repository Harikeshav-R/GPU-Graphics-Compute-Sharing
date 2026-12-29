# GPU-Graphics-Compute-Sharing

Investigating how graphics rendering and compute workloads can share a GPU spatially, so they execute simultaneously and efficiently without compromising correctness.

The initial target is native CUDA computation alongside OpenGL rendering in LIBERO/RLinf for robot learning; the longer-term goal includes Vulkan. The first feasibility review found no documented way to co-schedule native CUDA with an ordinary OpenGL context.

- [Current state and handoff](research/STATUS.md)
- [Research statement and plan](research/PLAN.md)
- [Working instructions](AGENTS.md)

The [stock Ascend baseline](research/BASELINE.md) compared separate CUDA and headless GL processes on one A100. All outputs matched, but async submission took 10.6% longer than forced serialization for long batches. GPU timestamp ranges intersected in a follow-up diagnostic. That does not distinguish spatial co-execution from preemption. See the [evidence criteria](research/EXPERIMENT.md). EPFL RTX VM access is pending.

The [CUDA progress experiment](research/PROGRESS.md) found increasingly long interruptions as rendering work increased. Its CUDA-only controls showed why overlapping kernel spans can mislead. The pattern fits time slicing but does not exclude partial sharing. The tested GPU did not expose the required Vulkan CUDA-in-Graphics interfaces.
