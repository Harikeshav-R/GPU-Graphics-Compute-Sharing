# Research statement and plan

## Original statement and provenance

On 2026-12-29, the user described the goal as enabling graphics and compute workloads on the same GPU using spatial sharing—specifically rendering and CUDA kernels—for robot-learning model training. The initial target is to make LIBERO/RLinf run CUDA kernels and OpenGL rendering in parallel on the same GPU with real spatial sharing rather than time slicing. The longer-term goal is a general-purpose CUDA and OpenGL/Vulkan solution. A cleaner mechanism is preferred, but undocumented APIs and other hacks are acceptable if needed.

The user identified [VUDA v1](https://arxiv.org/html/2605.01352v1) and [VUDA v2](https://arxiv.org/html/2605.01352v2) as relevant CUDA/Vulkan work. These are research leads, not evidence that their techniques work for OpenGL or the target workload.

## Scope and success criteria

- **Initial question:** Can the target workload execute native CUDA computation and OpenGL rendering simultaneously on one GPU, with correctness preserved?
- **First milestone:** demonstrate GPU-side overlap in a minimal representative workload; compare against the same asynchronous workload without the proposed sharing mechanism and verify outputs. CPU-side asynchronous submission alone is not sufficient evidence of GPU overlap.
- **Later milestones:** integrate with LIBERO/RLinf, evaluate end-to-end training throughput and correctness, then assess generalization to other workloads and graphics APIs. Investigate explicit resource partitioning separately from concurrency.
- Performance targets, exact correctness checks, workload versions, supported GPU/driver combinations, and evidence thresholds remain open. Simultaneous execution does not by itself establish improved throughput or isolation.

## Approaches and direction

The agreed direction is **OpenGL-first**: investigate the actual rendering and process boundaries and supported mechanisms, then consider undocumented or VUDA-style techniques if necessary. A Vulkan-first reproduction is an alternative with closer alignment to the papers but less direct coverage of the initial OpenGL target. The user selected OSC as the initial environment until the RTX VM is available; whether OSC can support the required graphics path is unverified.

## Proposed milestones — not started

1. Establish the available OSC environment and constraints, then map the LIBERO/RLinf workload and its rendering path. Evidence: configuration and versioned upstream sources. If the environment cannot support the required work, document the limitation rather than claiming a negative research result.
2. Compare supported and lower-level mechanisms, including relevant VUDA approaches, against OpenGL, process boundaries, portability, safety, and administrative constraints. Evidence: primary sources and explicit feasibility gaps.
3. Design and, with appropriate authorization and resources, run a minimal overlap/correctness study. Record reproducible conditions and negative or inconclusive results.
4. Integrate a viable mechanism into the target workload and measure correctness and end-to-end performance against a comparable baseline.
5. Evaluate broader APIs and resource allocation only after initial evidence supports the direction.

## Risks and decisions

Unknowns include GPU graphics support, driver behavior and version sensitivity, virtualization, process boundaries, timing instrumentation, synchronization and memory correctness, and the consequences of unsupported mechanisms. OSC offers no root or driver changes according to the user; RTX VM guest access does not establish host-level control. Revisit the approach when evidence or environment constraints warrant it. No experiments, installations, driver changes, or remote sharing are authorized by this plan alone.

## Source and product records

No substantive source review, implementation, experiments, or artifacts are recorded yet. Add evidence and analysis records as work begins; introduce a product source location only when its purpose is established.
