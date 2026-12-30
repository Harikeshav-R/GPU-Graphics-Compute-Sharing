# E14 — Vulkan instance creation and enumeration under loader variables: results

Recorded 2026-12-30. Base revision `f494aabf83746576481a5ac05215fd29b9edb5e3` plus the then-uncommitted study files. The preregistration [INSTANCE.md](INSTANCE.md) is frozen, including its "no result exists" status line and its one pre-collection [amendment](INSTANCE.md#amendments); results are kept here.

**Verdict: `selector-associated-loss`.** In the primary comparison (`L0 V1 Z1`), the assigned GPU was available with the EGL vendor selector absent (`E0`), `vkCreateInstance` returned `-9` (`VK_ERROR_INCOMPATIBLE_DRIVER`) with the Mesa-only selector (`E1`), and it was available again with Mesa followed by NVIDIA (`E2`). This is an association in one job, not an identified cause.

**Decision: the strict single-physical-device gate was met in 0 of 24 arms. E13b is not entered, Zink is not attempted, and no further GPU run follows from this study.**

## Matrix

`L` is `LD_LIBRARY_PATH` (removed / inherited), `V` the NVIDIA-only `VK_DRIVER_FILES` (absent / set), `Z` `MESA_LOADER_DRIVER_OVERRIDE=zink` (absent / set), `E` `__EGL_VENDOR_LIBRARY_FILENAMES`. All 24 arms completed with exit 0. `L` and `Z` changed no endpoint, `VkResult` or count (0 of 12 pairs each), so each cell below stands for four identical arms.

| `V` | `E` | `vkCreateInstance` | Physical / NVIDIA / UUID-matched | Endpoint | Arms |
| --- | --- | --- | --- | --- | --- |
| default | `E0` absent | 0 | 3 / 2 / 1 | `available` | 4 |
| default | `E1` Mesa only | 0 | 1 / 0 / 0 | `gpu-missing` | 4 |
| default | `E2` Mesa, NVIDIA | 0 | 3 / 2 / 1 | `available` | 4 |
| NVIDIA only | `E0` absent | 0 | 2 / 2 / 1 | `available` | 4 |
| NVIDIA only | `E1` Mesa only | **-9** | not enumerated | `instance-failed` | 4 |
| NVIDIA only | `E2` Mesa, NVIDIA | 0 | 2 / 2 / 1 | `available` | 4 |

Totals: 16 `available`, 4 `gpu-missing`, 4 `instance-failed`. Wherever an instance was created, enumeration returned `VK_SUCCESS`. The matched device (driver 580.95.05) advertised `VK_EXT_physical_device_drm` with `hasRender` and render numbers equal to the assigned node's. `E0` and `E2` did not differ in any of 8 pairs.

The arm closest to E13r (`L0 V1 Z1 E1`) returned `-9`. E13r did not retain its `VkResult` and was a different binary run, so this does not prove the cause of the [E13r stop](ZINK-RESULTS.md#e13b-stopped-at-vulkan-instance-creation).

## Limits

- **Enumeration is not access.** Successful arms listed two NVIDIA devices, one matching the assigned UUID, in a one-GPU allocation with `ConstrainDevices=yes`. No logical device was created and no GPU work ran, so nothing shows that the other device can or cannot be used. Why it enumerates is unknown.
- **No proof of cause.** The loader, ICD and driver mechanism behind the selector association is unidentified. The preregistered assumption that the NVIDIA ICD consults GLVND's selection was not tested. Only the Mesa-then-NVIDIA order was tried.
- One node, job, driver, loader and library build; each arm ran once, with no replicates. Installed implicit layers were neither inventoried nor disabled.
- Nothing about EGL initialization, Zink, rendering, CUDA interoperation, overlap or native OpenGL.

## Evidence

One job: `debug-nextgen`, one A100-PCIE-40GB non-MIG GPU allocated, 5 min limit, no retry, `COMPLETED 0:0` in 10 s. RHEL 9.6, driver 580.95.05, Mesa 24.2.8-5.el9_6, libglvnd 1.3.4, Vulkan loader 1.4.304. No job remained queued afterwards.

In [`instance/data/e14-attempt1/`](instance/data/e14-attempt1/):

- Raw: [`run.json`](instance/data/e14-attempt1/out/run.json) (all 24 rows), [discovery `result.json`](instance/data/e14-attempt1/out/e13a/result.json), [`job.log`](instance/data/e14-attempt1/job.log).
- Verdict: [`assessment.txt`](instance/data/e14-attempt1/assessment.txt).
- Submission: [`presubmit.txt`](instance/data/e14-attempt1/presubmit.txt), [`accounting.txt`](instance/data/e14-attempt1/accounting.txt), [`commands.txt`](instance/data/e14-attempt1/commands.txt).
- Integrity: [`manifest.sha256`](instance/data/e14-attempt1/manifest.sha256), [`post.txt`](instance/data/e14-attempt1/post.txt), [`SHA256SUMS`](instance/data/e14-attempt1/SHA256SUMS), [`source.tar.gz`](instance/data/e14-attempt1/source.tar.gz).

**Independent checks.** A separate reducer that imports nothing from the study code ([`reduce.py`](instance/independent/reduce.py), [`result.json`](instance/independent/result.json), [`SHA256SUMS`](instance/independent/SHA256SUMS)) reached the same verdict, re-derived the arm order and found 0 of 24 strict arms. A separate audit verified the hashes, source archive and frozen inputs, reproduced the assessment and ran the 27 focused tests.

**What the stdout and stderr hashes do and do not cover.** Raw per-arm stdout and stderr stayed private on the cluster and were not audited. `run.json` embeds each parsed probe line with the SHA-256 of its stdout; the audit reconstructed the JSON lines from the rows and matched all 24 hashes. That checks that the rows are consistent with the recorded hashes, not the private files themselves; the frozen assessor does not perform it. For stderr only sizes and `ERROR`/`WARNING` counts were recorded (`gpu-missing`: 146 bytes, one error; `instance-failed`: 201 bytes, two errors; `available`: none). Their messages are unknown here and support no causal claim.

**Privacy.** No UUID, PCI address, device node, environment value, account, user, host or job identifier is in the evidence; private values in the commands are replaced. The audit's privacy scan found no private identifier.

## Reproduction

Offline, without a cluster (`reduce.py` rewrites its `result.json`):

```sh
cd research/instance
python3 -B -m unittest test_run test_assess
python3 -B assess.py data/e14-attempt1/out
python3 -B independent/reduce.py
```

Collection as run is in [`commands.txt`](instance/data/e14-attempt1/commands.txt); the procedure is in [INSTANCE.md](INSTANCE.md#reproduction):

```sh
bash job.sh stage NEWDIR f494aabf83746576481a5ac05215fd29b9edb5e3   # workstation; transfer privately
ACCOUNT="$ACCOUNT" bash job.sh submit                               # login node, in NEWDIR/instance
bash job.sh sanitize "$EXTRA_RE" job.log out                        # workstation, on fetched evidence
```

The harness runs each arm as `./probe L V Z E` with the assigned CUDA UUID as 16 raw bytes on standard input. The one-attempt budget is spent; these commands do not authorize another submission.

## Next: E15 (planned, not preregistered or run)

A standalone safety review, with no GPU run, under [the plan](PLAN.md#next-direction-after-e13r-and-e14). E13b's exactly-one-device gate is not relaxed, and nothing is run on an allocation where device selection is ambiguous.
