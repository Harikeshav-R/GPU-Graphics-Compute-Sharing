# GPU-Graphics-Compute-Sharing

Investigating how graphics rendering and compute workloads can share a GPU spatially, so they execute simultaneously and efficiently without compromising correctness.

The initial target is CUDA computation alongside OpenGL rendering in LIBERO/RLinf for robot learning; the longer-term goal is general-purpose graphics–compute sharing, including Vulkan. Research and experiments have not started.

- [Current state and handoff](research/STATUS.md)
- [Research statement and plan](research/PLAN.md)
- [Working instructions](AGENTS.md)

OSC is the initial environment; access to an EPFL RTX VM is pending. Setup and access instructions are not yet established.
