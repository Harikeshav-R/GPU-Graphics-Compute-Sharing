# GPU-Graphics-Compute-Sharing

Investigating how graphics rendering and compute workloads can share a GPU spatially, so they execute simultaneously and efficiently without compromising correctness.

The initial target is native CUDA computation alongside OpenGL rendering in LIBERO/RLinf for robot learning; the longer-term goal includes Vulkan. The first feasibility review found no documented way to co-schedule native CUDA with an ordinary OpenGL context.

In a later Vulkan comparison, PTX launched inside the Vulkan device finished a small graphics-plus-compute job in about half the serial time, while the same PTX launched from a CUDA context did not ([E04](research/LAUNCH.md#outcomes)). This is not proof of simultaneous execution and not a result for native OpenGL. See also the inconclusive first run ([E03](research/QUEUE.md#outcomes)) and the short-burst follow-up ([E05](research/BURSTS.md#outcomes)).

[Follow-up studies](research/DOMAIN.md) found that only a queue from the dedicated compute-only family compressed; a second graphics queue did not. On that route, a timestamp study saw both chains progress in the same 2 ms windows, conditional on clock assumptions and without a working serial control. With a 256×256 render and many compute blocks, no tested route compressed.

- [Current state and handoff](research/STATUS.md)
- [Research statement and plan](research/PLAN.md)
- [Working instructions](AGENTS.md)

The [stock Ascend baseline](research/BASELINE.md) compared separate CUDA and headless GL processes on one A100. All outputs matched, but async submission took 10.6% longer than forced serialization for long batches. GPU timestamp ranges intersected in a follow-up diagnostic. That does not distinguish spatial co-execution from preemption. See the [evidence criteria](research/EXPERIMENT.md). EPFL RTX VM access is pending.

The [CUDA progress experiment](research/PROGRESS.md) found increasingly long interruptions as rendering work increased. Its CUDA-only controls showed why overlapping kernel spans can mislead. The pattern fits time slicing but does not exclude partial sharing. The tested GPU did not expose the required Vulkan CUDA-in-Graphics interfaces. Next is to qualify a supported path for native CUDA on suitable hardware.
