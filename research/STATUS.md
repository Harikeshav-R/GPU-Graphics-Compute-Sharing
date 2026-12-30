# Current state

Last meaningful update: 2026-12-30 · E06–E08 and E06b queue-route and pressure studies. Repository records are canonical.

## Objective and status

Investigate true simultaneous execution of native CUDA and OpenGL rendering on one NVIDIA GPU for LIBERO/RLinf robot learning, then generalize to other workloads and APIs including Vulkan. See the [research statement and plan](PLAN.md).

**Conditional joint progress seen only with PTX on the dedicated compute-only queue family of a Vulkan device, on a toy workload. It did not extend to compression under wider workloads. Native CUDA with OpenGL remains unresolved.**

- [E06](DOMAIN.md#e06-not-established): **Not established**. The preregistered 1 ms bins were narrower than the PTX timing uncertainty, so the detector was blind; this is not evidence against joint progress.
- [E06b](DOMAIN.md), a fresh job with 2 ms bins chosen after E06: compute-only is a **candidate**, with 240/240 full bins holding progress of both chains (five consecutive per dual row). This is conditional on the assumed clock-rate bound and timestamp ordering. Graphics queue, second graphics-family queue and native routes are not established. The primary forced-serial control is blind; the secondary affine control fails as preregistered, apparently (post hoc) because a 2 ms bin contains the serial handoff. Not proof of simultaneity.
- [E07](DOMAIN.md#e07-only-the-compute-only-route-compresses): only the compute-only family compresses (4/4). The graphics queue itself, a second graphics-family queue and native CUDA do not (0/4 each), so a common device plus an extra queue is not sufficient.
- [E08](DOMAIN.md#e08-criterion-not-met-in-all-four-conditions): with a 256×256 raster proxy (timed copy to a buffer) and many PTX blocks, none of the four conditions compresses (0/4 restarts each). Cause not separated.
- [E03](QUEUE.md#outcomes): **Inconclusive** (solo ratio above 2 after calibration drift), although the Vulkan CUDA-launch dispatch worked and all outputs were exact.
- [E04](LAUNCH.md#outcomes): **candidate launch-path contrast** in all five pairs. PTX embedded in the Vulkan device finishes a two-chain job in about 0.52 of serial time; the same PTX from a CUDA primary context takes about serial time or slightly more.
- [E05](BURSTS.md#outcomes): short dependent bursts turn over in under 2 ms per row in both backends, **forced serial included**, so turnover says nothing about concurrency. Only embedded compresses (5/5, native 0/5).

The embedded compression disfavors exclusive serial service of the two sides at unchanged solo rates, given limited overhead. None of E03–E08 proves simultaneous instruction issue or SM co-residency, identifies why routes differ (queue family, engine, channel, context, barriers), or says anything about native OpenGL.

Earlier native-GL evidence is unchanged. [E02](PROGRESS.md) found 1, 3 and 9 long gaps per CUDA chain with increasing GL shader work, none alone or in forced orders. All five restarts passed the planned progress controls and output checks. A gap even appeared after GL completion under the timing assumptions. This favors time slicing over uninterrupted sharing but is not a GPU-wide execution verdict. Both documented Vulkan CIG prerequisites were negative on the tested Ascend A100.

[E01a/b](BASELINE.md) remains the stock two-process reference. Async took 10.6% longer for long batches and 2.0% longer for the short control. Its supplemental trace intersections are not evidence of sustained joint progress. E02 deliberately used a different CUDA workload.

| Milestone | Evidence and current limit |
| --- | --- |
| 1. Workload and environment — partial | [RLinf v0.4 reference](WORKLOAD.md): synchronous π0 PPO places rendering in spawned simulator processes and policy CUDA in separate workers. The usual action/observation loop is dependent. Installed versions and runtime placement are not known. [OSC policy](OSC.md), [A01 login checks](ACCESS.md) and [A02](PREFLIGHT.md): Ascend direct EGL verified; Cardinal login only. |
| 2. Mechanism assessment — native path open | [Supported paths](SUPPORT.md): interop provides sharing and ordering, no documented native GL context join found. [VUDA and Zink](VUDA.md): both papers tested Vulkan; neither design is approved for deployment on OSC. Zink + CIG gated out here. [Queue routes](DOMAIN.md): only the compute-only family compressed. |
| 3. Minimal study — baselines and Vulkan comparator measured | [E01 criteria](EXPERIMENT.md), [GL timing](TIMING.md), [baseline](BASELINE.md), [detector review](DISCRIMINATOR.md), [E02](PROGRESS.md), [E03](QUEUE.md), [E04](LAUNCH.md), [E05](BURSTS.md), [E06–E08 and E06b](DOMAIN.md). E03 onward use Vulkan graphics, not OpenGL. One conditional two-sided progress candidate (Vulkan toy workload); no mechanism for native CUDA or GL. |
| 4–5. Integration, throughput, broader APIs and allocation — not started | No inference about learning quality, performance gain or resource isolation from scheduling alone. |

## Next actions and ownership

1. **Next investigator:** do not assume a common device or an extra queue is sufficient ([plan](PLAN.md#next-direction-after-e06e08)). First priority: qualify a native scheduling path on EPFL hardware where permitted: confirm permission and GPU pass-through, then recheck both the CUDA Vulkan CIG attribute and `VK_NV_external_compute_queue`. On OSC, next separate the cause of the E08 loss by controlling transfer and barrier work and matching solo service times, before scaling further. Treat translated OpenGL as a separate gate. No VUDA-style work without approval, no LIBERO integration yet, no external contact. Do not substitute a Vulkan command-buffer launch for native CUDA. No job left running.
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
- E02: `PVTSU_lAHOA8xKD84BxjvPzgAGTS0` (`AT_RISK`, 2026-12-29 23:21:05 UTC). GitHub MCP confirmed private Project, public repository, zero items and six mapped updates; no divergence on pre-write check. Appended objective, milestones and progress/capability status only. Exact body and status verified by ID; no pending status sync.
- E03–E05: `PVTSU_lAHOA8xKD84BxjvPzgAGTWs` (`AT_RISK`, 2026-12-30 00:12:03 UTC). GitHub MCP confirmed private Project, public repository, zero items and the seven mapped updates, E02 latest. Their IDs, statuses and creation times matched this list and showed no conflict; earlier bodies were not compared byte for byte. Appended the E03–E05 status version; exact body verified by ID. No pending status sync.
- E06–E08 and E06b: `PVTSU_lAHOA8xKD84BxjvPzgAGTYs` (`AT_RISK`, 2026-12-30 00:46:26 UTC). GitHub MCP confirmed private Project, public repository, zero items and eight updates, E03–E05 latest, with body lengths matching earlier reads; no conflict. Appended the new status version; exact body verified by ID, and the eight prior entries unchanged from the pre-write fetch. No pending status sync.
- Individual milestone items remain pending: MCP `add_project_item` accepts existing issues or PRs, not drafts. Do not create public issues or mirror other material without approval.
