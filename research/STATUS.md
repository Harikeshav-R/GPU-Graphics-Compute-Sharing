# Current state

Last meaningful update: 2026-12-29.

## Objective and status

Investigate true spatial co-execution of CUDA workloads and OpenGL rendering on the same GPU, initially for LIBERO/RLinf robot learning and eventually for general graphics–compute workloads. See the [research statement and plan](PLAN.md).

**Status:** Workspace records established. Feasibility investigation, implementation, and experiments are deferred at the user's request. No project-specific results or validated mechanism yet.

## Environment

- **Current direction:** proceed with [OSC computing clusters](https://www.osc.edu/services/cluster_computing) until EPFL RTX VM access is available. User reports SSH access, no root, and no ability to change drivers. Specific GPU, driver, graphics support, and allocation are unknown.
- **Future option:** EPFL RTX GPU VM, not yet available; guest-to-host GPU access and driver control are unknown. An A100 account is another option; its configuration and suitability are unverified.

## Ownership, blockers, and next actions

- No active research work or assigned owner. Resume investigation only when the user requests it.
- When resumed, establish OSC's actual GPU and graphics capabilities and relevant usage constraints; assess whether the first milestone can be tested there without privileged changes. If not, record the blocker and reassess when RTX VM access is available.
- Inspect the LIBERO/RLinf rendering and process boundaries and investigate supported mechanisms before undocumented alternatives. Establish a GPU-side overlap and correctness measurement plan before experiments.
- Open decisions: exact workload and versions, hardware/driver configuration, supported mechanism, proof of overlap, correctness criteria, and benchmark metrics.

## Evidence and sync

The objective and access constraints above come from the user's statements. The [plan](PLAN.md) links the user-supplied VUDA papers; their claims have not been independently validated for this project. No experiment artifacts exist.

GitHub mirror: [GPU Graphics–Compute Sharing, project #1](https://github.com/users/Harikeshav-R/projects/1), owned by `Harikeshav-R`. The project was private when checked on 2026-12-29; the repository is public. The user approved sharing the research objective, planned milestones, and status. Project status update `PVTSU_lAHOA8xKD84BxjvPzgAGTHc` contains the initial summary, created 2026-12-29 21:26:27 UTC. It summarizes this file and [PLAN.md](PLAN.md), not their complete contents; its publication status reflects that time. Pending: individual milestone items; the GitHub MCP exposed no draft-item creation method. No issues have been created. Do not share additional content categories without approval.
