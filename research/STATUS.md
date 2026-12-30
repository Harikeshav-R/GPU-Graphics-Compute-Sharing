# Current state

Last meaningful update: 2026-12-30 · E11 route contrast beside native OpenGL: No transfer under test; next is E12 design. Repository records are canonical.

## Objective and status

Investigate true simultaneous execution of native CUDA and OpenGL rendering on one NVIDIA GPU for LIBERO/RLinf robot learning, then generalize to other workloads and APIs including Vulkan. See the [research statement and plan](PLAN.md).

**E11 (one job) is No transfer under test: the Vulkan contrast reproduced (embedded compute-only PTX compressed 4/4, `C` 0.519; native CUDA 0/4), but beside native EGL OpenGL neither route did (0/4, `C` 1.012–1.022). This is no proof of exclusion and identifies no cause.**

**E10 (two jobs, fixed work, 49152-byte request) is Inconclusive: a preregistered order-effect gate failed in each job, and job B also had two restarts above the 0.90 threshold. Descriptively, slower dual / faster serial ready time went from 1.08–1.17 to 0.97–1.01: relief of a dual penalty toward parity, not demonstrated useful compression.**

**E09 produced candidate compression in 10/18 cells, criterion not met in 5, mixed in 1, and inconclusive in 2. Readback-path comparisons found no material improvement: 9/12 were not material and 3/12 inconclusive. E09b and E09c both left the width-256 reservation decision inconclusive. Their descriptive ready-time ratios were 0.832–0.864 and 0.817–0.845, respectively. Native CUDA with OpenGL remains unresolved.**

- [E11](BRIDGE-RESULTS.md) ([preregistration](BRIDGE.md)): No transfer under test. All gates, positive control, 768-row replay and independent reduction passed; excluded warm-up rows in two cell-A processes were slow. One A100, driver and job; GL, second context and compiler are confounded.
- [E10](DOSE-RESULTS.md): Inconclusive; no dual-specific verdict. Solo and serial arms changed little. A separate solo probe supported median interval depth 8/6/4/3 per SM at 0/24576/40960/49152 bytes; this is not measured occupancy and supports no residency claim. Clocks were unlocked and order effects present.
- [E09](PRESSURE.md): candidate compression in 10/18 non-reference cells; criterion not met in 5, mixed in 1, and inconclusive in 2. These are elapsed-time results on a Vulkan/PTX proxy, not proof of simultaneous issue or native CUDA/OpenGL sharing.
- E09 readback-path comparisons: 9/12 were not material and 3/12 inconclusive; none was a material improvement.
- [E09b](PRESSURE.md) and E09c: both width-256 reservation decisions were inconclusive. Ready-time ratios 0.832–0.864 and 0.817–0.845 are descriptive only. No occupancy/residency effect was measured; neither study establishes partitioning or its necessity.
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
| 3. Minimal study — baselines and Vulkan comparator measured | [E01 criteria](EXPERIMENT.md), [GL timing](TIMING.md), [baseline](BASELINE.md), [detector review](DISCRIMINATOR.md), [E02](PROGRESS.md), [E03](QUEUE.md), [E04](LAUNCH.md), [E05](BURSTS.md), [E06–E08 and E06b](DOMAIN.md), [E09/E09b/E09c](PRESSURE.md), [E10](DOSE-RESULTS.md) ([protocol](DOSE.md)), [E11](BRIDGE-RESULTS.md). E09 and E10 use Vulkan graphics/PTX proxies; E11 adds native EGL OpenGL and native CUDA, with no compression beside GL. No mechanism for native CUDA or GL is established. |
| 4–5. Integration, throughput, broader APIs and allocation — not started | No inference about learning quality, performance gain or resource isolation from scheduling alone. |

## Next actions and ownership

1. **E12, planned:** preregister shared versus split Vulkan logical devices with the same compute-only PTX, described in [the plan](PLAN.md#next-direction-after-e11). No implementation or job yet. No repeat GL tuning.
2. **EPFL native-path gates remain open:** confirm permission and whether the GPU is passed through or virtualized; then check both the CUDA Vulkan CIG attribute and `VK_NV_external_compute_queue` before building or claiming a supported native scheduling path. A Vulkan proxy result does not establish native CUDA/OpenGL overlap. No job remains running.
3. Preserve the existing no-integration gate: confirm the intended RLinf configuration, package and asset revisions, and trace independent work without changing observation age only after a viable mechanism and native correctness evidence exist. No unsupported driver work or external contact without approval.

**Authorization and environment:** routine bounded GPU jobs remain covered by the 2026-12-29 approval on the selected OSC project; jobs ended. Ask before substantial compute, new spending, privileged changes or additional external sharing. No system-wide GPU switch capture pending OSC guidance on isolation and permission. No support request sent. EPFL RTX VM access is pending; guest hardware exposure and host control are unknown.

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
- E09: `PVTSU_lAHOA8xKD84BxjvPzgAGTfE` (`AT_RISK`, 2026-12-30 02:02:57 UTC). Sync worker confirmed the private Project update by ID and exact body; all nine prior updates were unchanged. Only the approved high-level objective, milestones and status were mirrored. No pending status sync.
- E10: `PVTSU_lAHOA8xKD84BxjvPzgAGTsE` (`AT_RISK`, 2026-12-30 04:34:55 UTC). GitHub MCP confirmed private Project, public repository, zero items and ten mapped updates, E09 latest, with no divergence on pre-write check. Appended high-level objective, E10 status and planned E11 only. Exact body verified by ID; the ten prior entries unchanged from the pre-write fetch. No pending status sync.
- E11: `PVTSU_lAHOA8xKD84BxjvPzgAGTy0` (`AT_RISK`, 2026-12-30 05:36:06 UTC). GitHub MCP confirmed private Project, public repository, zero items and eleven mapped updates, E10 latest, with no divergence on pre-write check. Appended high-level objective, E11 status and planned E12 only. Exact body verified by ID; the eleven prior entries unchanged from the pre-write fetch. No pending status sync.
- Individual milestone items remain pending: MCP `add_project_item` accepts existing issues or PRs, not drafts. Do not create public issues or mirror other material without approval.
