# Current state

Last meaningful update: 2026-12-29 · E03–E05 Vulkan comparator milestone closed. Repository records are canonical.

## Objective and status

Investigate true simultaneous execution of native CUDA and OpenGL rendering on one NVIDIA GPU for LIBERO/RLinf robot learning, then generalize to other workloads and APIs including Vulkan. See the [research statement and plan](PLAN.md).

**Vulkan-embedded PTX compresses against serial; CUDA launched from its own context does not. Native CUDA with OpenGL remains unresolved.**

- [E03](QUEUE.md#outcomes): **Inconclusive** (solo ratio above 2 after calibration drift), although the Vulkan CUDA-launch dispatch worked and all outputs were exact.
- [E04](LAUNCH.md#outcomes): **candidate launch-path contrast** in all five pairs. PTX embedded in the Vulkan device finishes a two-chain job in about 0.52 of serial time; the same PTX from a CUDA primary context takes about serial time or slightly more.
- [E05](BURSTS.md#outcomes): short dependent bursts turn over in under 2 ms per row in both backends, **forced serial included**, so turnover says nothing about concurrency. Only embedded compresses (5/5, native 0/5).

The embedded compression disfavors exclusive serial service of the two sides at unchanged solo rates, given limited overhead. It does **not** prove simultaneous instruction issue, does not show that separate contexts cause the contrast, and says nothing about native OpenGL.

Earlier native-GL evidence is unchanged. [E02](PROGRESS.md) found 1, 3 and 9 long gaps per CUDA chain with increasing GL shader work, none alone or in forced orders. All five restarts passed the planned progress controls and output checks. A gap even appeared after GL completion under the timing assumptions. This favors time slicing over uninterrupted sharing but is not a GPU-wide execution verdict. Both documented Vulkan CIG prerequisites were negative on the tested Ascend A100.

[E01a/b](BASELINE.md) remains the stock two-process reference. Async took 10.6% longer for long batches and 2.0% longer for the short control. Its supplemental trace intersections are not evidence of sustained joint progress. E02 deliberately used a different CUDA workload.

| Milestone | Evidence and current limit |
| --- | --- |
| 1. Workload and environment — partial | [RLinf v0.4 reference](WORKLOAD.md): synchronous π0 PPO places rendering in spawned simulator processes and policy CUDA in separate workers. The usual action/observation loop is dependent. Installed versions and runtime placement are not known. [OSC policy](OSC.md), [A01 login checks](ACCESS.md) and [A02](PREFLIGHT.md): Ascend direct EGL verified; Cardinal login only. |
| 2. Mechanism assessment — native path open | [Supported paths](SUPPORT.md): interop provides sharing and ordering, no documented native GL context join found. [VUDA and Zink](VUDA.md): both papers tested Vulkan; neither design is approved for deployment on OSC. Zink + CIG gated out here. |
| 3. Minimal study — baselines and Vulkan comparator measured | [E01 criteria](EXPERIMENT.md), [GL timing](TIMING.md), [baseline](BASELINE.md), [detector review](DISCRIMINATOR.md), [E02](PROGRESS.md), [E03](QUEUE.md), [E04](LAUNCH.md), [E05](BURSTS.md). E03–E05 use Vulkan graphics, not OpenGL. No qualified two-sided execution witness and no mechanism for native CUDA or GL. |
| 4–5. Integration, throughput, broader APIs and allocation — not started | No inference about learning quality, performance gain or resource isolation from scheduling alone. |

## Next actions and ownership

1. **Next investigator:** find a supported way to put native CUDA in the same scheduling domain as graphics, with [E04](LAUNCH.md)'s embedded arm as the positive comparison. On an authorized EPFL environment, first confirm permission and how the GPU is exposed (pass-through or virtualized), then recheck both prerequisites: the CUDA Vulkan CIG attribute and `VK_NV_external_compute_queue` ([plan](PLAN.md#next-direction-after-e03e05)). Treat translated OpenGL as a separate gate. No VUDA-style work without approval. Do not rerun the stock cadence studies or start LIBERO integration on this evidence. Do not substitute a Vulkan command-buffer launch for native CUDA. No job left running.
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
- Individual milestone items remain pending: MCP `add_project_item` accepts existing issues or PRs, not drafts. Do not create public issues or mirror other material without approval.
