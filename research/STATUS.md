# Current state

Last meaningful update: 2026-12-29 · Ascend stock baseline E01a and follow-up diagnostic E01b. Repository records are canonical.

## Objective and status

Investigate true simultaneous execution of native CUDA and OpenGL rendering on one NVIDIA GPU for LIBERO/RLinf robot learning, then generalize to other workloads and APIs including Vulkan. See the [research statement and plan](PLAN.md).

**Stock async was slower; spatial co-execution remains unresolved.** [E01a/b](BASELINE.md) tested separate native CUDA and GL processes on one Ascend A100. All outputs matched. Async took 10.6% longer for long batches and 2.0% longer for the short GL control versus the average forced order. Only the supplemental trace screen found eligible ranges: they intersected CUDA spans in 10/10 measured async batches and 0/10 in either serial order. Preemption can produce this pattern.

| Milestone | Evidence and current limit |
| --- | --- |
| 1. Workload and environment — partial | [RLinf v0.4 reference](WORKLOAD.md): synchronous π0 PPO places rendering in spawned simulator processes and policy CUDA in separate workers. The usual action/observation loop is dependent. Installed versions and runtime placement are not known. [OSC policy](OSC.md), [A01 login checks](ACCESS.md) and [A02](PREFLIGHT.md): Ascend direct EGL verified; Cardinal login only. |
| 2. Mechanism assessment — initial review complete | [NVIDIA and Khronos](SUPPORT.md): interop provides sharing and ordering, not a documented native GL scheduling path. Time slicing is the working hypothesis, not a measurement. [VUDA v1/v2](VUDA.md) evaluate Vulkan. Neither is approved for use on OSC. |
| 3. Minimal study — baseline measured, mechanism comparison pending | [E01 criteria](EXPERIMENT.md), [GL timing](TIMING.md), [baseline and artifacts](BASELINE.md). No qualified execution witness or approved mechanism-on comparison. |
| 4–5. Integration, throughput, broader APIs and allocation — not started | No inference about learning quality, performance gain or resource isolation from scheduling alone. |

## Next actions and ownership

1. **Next investigator:** prioritize a measurement that excludes preemption. Preserve the matched controls and distinguish a same-process experiment from the existing two-process baseline. Check [A03 counter failures](PROFILING.md) and available authorized instrumentation before measuring a candidate mechanism. No job left running.
2. **Authorization:** on 2026-12-29 the user approved routine GPU submissions without per-job confirmation on the selected OSC project. Keep jobs bounded and respect allocation and site limits. Ask before substantial compute, new spending, privileged changes or additional external sharing. No system-wide GPU switch capture pending OSC guidance on isolation and permission. No support request sent. EPFL RTX VM access is pending; guest hardware exposure and host control are unknown.
3. **Before integration:** confirm the intended RLinf config, package and asset revisions, and trace independent work without changing observation age. If no usable graphics or measurement path exists, preserve the blocker and reassess on an authorized RTX environment. No unsupported driver work without explicit permission.

## GitHub mirror

[GPU Graphics–Compute Sharing, Harikeshav-R Project #1](https://github.com/users/Harikeshav-R/projects/1) is the coordination view. Project private, repository public when checked 2026-12-29. Only objective, planned milestones and status approved. No push or public issues authorized.

- Initial summary `PVTSU_lAHOA8xKD84BxjvPzgAGTHc` (2026-12-29 21:26:27 UTC): setup and prior deferral, preserved as history.
- F01: `PVTSU_lAHOA8xKD84BxjvPzgAGTJw` (`ON_TRACK`, 2026-12-29 21:52:09 UTC). GitHub MCP pre-write check: private Project, no items and only the mapped initial update; no conflicting edits. Appended and verified exact summary text by ID. Mirrored objective, milestone sequence and status from this file and [PLAN.md](PLAN.md), not detailed findings, account information or the study protocol. No pending status sync.
- A02: `PVTSU_lAHOA8xKD84BxjvPzgAGTLM` (`ON_TRACK`, 2026-12-29 22:07:26 UTC). GitHub MCP checked the private Project, zero items and both prior updates (latest F01 text unchanged). No conflict. Appended objective, milestones and sequential preflight status only; exact text verified by ID. No pending status sync.
- A03: `PVTSU_lAHOA8xKD84BxjvPzgAGTMA` (`AT_RISK`, 2026-12-29 22:18:25 UTC). GitHub MCP confirmed private Project, zero items and three prior updates, F01 and A02 text unchanged. No conflict. Appended objective, milestones and measurement status only. Verified exact text by ID; no pending status sync.
- A04: `PVTSU_lAHOA8xKD84BxjvPzgAGTM0` (`AT_RISK`, 2026-12-29 22:28:16 UTC). GitHub MCP confirmed private Project, zero items and four expected updates, with F01, A02 and A03 text unchanged. No conflict. Appended objective, milestones and timing status only. Verified exact text by ID; no pending status sync.
- E01a/b: `PVTSU_lAHOA8xKD84BxjvPzgAGTNo` (`AT_RISK`, 2026-12-29 22:40:21 UTC). GitHub MCP checked private Project, zero items and five prior updates; latest A04 text unchanged. No conflict. Appended objective, planned milestones and baseline status only. Verified exact text by ID; no pending status sync.
- Individual milestone items remain pending: MCP `add_project_item` accepts existing issues or PRs, not drafts. Do not create public issues or mirror other material without approval.
