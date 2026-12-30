# E14 — Vulkan instance creation and enumeration under loader environment variables

**Status: preregistration. No job has run and no result exists.** Written 2026-12-30. Base revision `f494aab`; local changes: the frozen E13a ([ZINK.md](ZINK.md), `zink/`) and E13r ([TRANSLATED.md](TRANSLATED.md), `translated/`) records, unchanged, plus this record and `instance/`. No run before review of this record and code. Decision rules do not change after collection; earlier changes are listed under [amendments](#amendments).

## Why

E13r stopped at its hardware gate with `guard.stop=vk-instance` ([transcript](translated/data/e13r-attempt1/out/probe.stdout), [run record](translated/data/e13r-attempt1/out/run.json)): `vkCreateInstance` did not return `VK_SUCCESS`, and the `VkResult` was not retained. Its process had no `LD_LIBRARY_PATH`, the NVIDIA-only `VK_DRIVER_FILES`, `MESA_LOADER_DRIVER_OVERRIDE=zink` and the Mesa-only `__EGL_VENDOR_LIBRARY_FILENAMES`. That run does not say which, if any, of these mattered. E13r stays as recorded; E14 is a separate diagnostic.

## Question and hypothesis

Which of these process environment settings change whether a Vulkan instance can be created and the assigned GPU enumerated?

**Primary hypothesis:** the Mesa-only EGL vendor selector removes availability of the assigned NVIDIA GPU. [Assumption] The NVIDIA ICD may consult GLVND's EGL vendor selection while initializing. The probe makes no EGL call and this mechanism is neither verified nor tested by E14.

## Design

One `debug-nextgen` job: one node, one non-MIG GPU, five minutes with a 240 s backstop for the harness, **one attempt, no retry**. Instance creation and physical-device queries only: no `VkDevice`, EGL or GL call, instance extension, explicit layer, hook or custom manifest; no GPU work, install, driver, system or monitoring change. The selection boundary is that of [E12](SPLIT.md): the Slurm-established CUDA mask; assigned identity from the frozen [`zink/device.py`](zink/device.py) (the two steps below); E13r's trust checks on the system manifests and libraries, here including the NVIDIA EGL manifest and library.

**Identity is queried twice before the arms**, both without `LD_LIBRARY_PATH` and each `nvidia-smi` query scoped (`-i`) to the assigned GPU:

1. E13a discovery, run once in its own process, applies `device.py`'s full identity checks (CUDA, `nvidia-smi` non-MIG, sysfs PCI and render node) and opens and closes the node.
2. After the library trust gates pass, `run.py`'s `assigned_gpu` repeats the identity checks once in the parent (a new CUDA query and scoped `nvidia-smi` query, sysfs PCI and render node; the node is not opened). The UUID from that CUDA query and the render numbers derived there are what every child receives.

The second step does not compare its result with the discovery record; both apply the same gates to the same Slurm mask.

Every arm is a fresh process of the same binary ([`probe.cpp`](instance/probe.cpp), linked as E13r, `VK_API_VERSION_1_2`). The parent takes the assigned GPU's CUDA UUID and render node from one mapping query and passes the UUID as 16 raw bytes on the child's standard input; it is never recorded or printed. Before touching Vulkan the child requires one CUDA device with that UUID whose sysfs render node is the assigned one.

| Factor | Variable | Levels |
| --- | --- | --- |
| `L` | `LD_LIBRARY_PATH` | 0 removed; 1 the value inherited from the login/job environment, never synthesized |
| `V` | `VK_DRIVER_FILES` | 0 absent; 1 E13r's NVIDIA manifest only |
| `Z` | `MESA_LOADER_DRIVER_OVERRIDE` | 0 absent; 1 `zink` |
| `E` | `__EGL_VENDOR_LIBRARY_FILENAMES` | 0 absent; 1 `50_mesa.json`; 2 `50_mesa.json:10_nvidia.json` (installed, `/usr/share/glvnd/egl_vendor.d/`) |

All 24 combinations run once, whatever their `VkResult`s. **Order and randomness:** `itertools.product((0,1),(0,1),(0,1),(0,1,2))` over `(L,V,Z,E)` in sorted order, shuffled by `random.Random(1401).shuffle`. `DISPLAY` and `WAYLAND_DISPLAY` are absent in every arm; only whether they were originally set is recorded. No other selection override is allowed. Every child also gets `VK_LOADER_DEBUG=error,warn`; its stderr stays private and only error and warning counts are kept. `LD_DEBUG` is not used.

`L0 V1 Z1 E1` is the arm closest to E13r. `L1 V0 Z0 E0` is default-like.

### Per arm

One JSON line, schema `e14.probe.v1`: the factors; `status` and `reason`; `identity_match`; the numeric `instance_result` (`vkCreateInstance`) and `enumerate_result`; `device_count`; `matched_count` (devices whose `deviceUUID` equals CUDA's); `nvidia_count`; and, only when exactly one matches, its driver name and info, whether `VK_EXT_physical_device_drm` is advertised, `hasRender` and whether the render numbers match. No UUID, PCI address, device node or environment value is printed, and no other device's properties.

Probe exit 0 means the row is data, including any Vulkan failure; a returned non-success `VkResult` does not stop the run. **Anything else aborts it at that arm, with no further arm and no retry:** a crash, a timeout (15 s per arm), a guard failure (exit 2, including `uuid-input` and `uuid-mismatch`), any other nonzero exit, output matching an identifier pattern, or a row failing the per-row checks below (`run.py` applies the assessor's own `check_row`). The offending row is kept. A printed line does not excuse a later crash or hang. No arm starts that could overrun the harness budget. There is no in-process fallback.

## Decision

[`assess.py`](instance/assess.py) `EVIDENCE_DIR` recomputes the verdict offline from `out/run.json` and `out/e13a/result.json`.

### Study gates

Any failure makes the verdict `inconclusive`; recorded rows are still tabulated, descriptively.

- Seed, base revision, preflight, E13a discovery (`pass`, result hash), NVIDIA Vulkan and EGL library trust, CUDA mask present, no inherited loader-selection variable, run complete.
- `LD_LIBRARY_PATH` was inherited; otherwise `L=1` does not exist.
- Exactly 24 rows, unique, in the order above.
- In every row: the recorded environment classes match its arm; exit 0 without timeout; a well-formed `ok` probe line for that arm; assigned identity unchanged; nulls and counts consistent with the `VkResult`s.

One crashing or hanging arm therefore leaves the whole study inconclusive, including the primary comparison, and the arms after it are never run. A crash is not evidence about the factor it occurred under.

### Endpoint

Per arm, the first that applies: `instance-failed` (`instance_result != 0`); `enumeration-failed` (`enumerate_result != 0`, including `VK_INCOMPLETE`); `gpu-missing` (no matched device); `gpu-duplicated` (more than one); `available` (exactly one). `available` is the success endpoint. A **separate, stricter** gate, `strict_single_device`, also requires exactly one physical device in total. Default-loader success without the assigned GPU is `gpu-missing`, not success. More than one physical device is unsafe for E13b even when `available`.

### Primary comparison

Only `L0 V1 Z1`, `E1` against `E0` and `E2`:

| Verdict | `E0`, `E1`, `E2` available | Reading |
| --- | --- | --- |
| `selector-associated-loss` | yes, no, yes | loss associated with the Mesa-only selector in this job; `E1`'s endpoint says whether instance creation or assigned-GPU enumeration failed |
| `e13r-failure-not-reproduced` | yes, yes, yes | says nothing either way about why E13r failed |
| `common-failure-unresolved` | no, no, no | unresolved; endpoints and `VkResult`s may differ and are reported |
| `mixed` | anything else | described, not interpreted |

### Diagnostics

Descriptive only, never changing the verdict. For each of `L`, `V`, `Z` and the three `E` level pairs, every single-factor pair with all else equal, listing those whose endpoint, `VkResult`s or counts differ (`diagnostics`). `e_patterns` gives the `E0/E1/E2` endpoints in each of the eight `L,V,Z` contexts, which shows whether adding NVIDIA after Mesa (`E2`) restores availability and whether an effect depends on context (interaction). `table` holds the numeric outcomes of all rows. `loader_log` counts (occurrences of `ERROR` and `WARNING` in private stderr) are not used by any rule.

## Limits

- One node, job, driver, loader and library build; each arm runs once. There are no replicates or statistics, so an intermittent failure cannot be told from a factor effect.
- An association with an environment setting does not identify a cause inside the loader, ICD or driver. Child processes on one node are not isolated from state that persists between them.
- Installed implicit Vulkan layers are neither inventoried nor disabled, and can affect every arm.
- `L=1` is one particular inherited path; the result says nothing about other module environments.
- The probe links EGL and OpenGL libraries as E13r did but calls neither. It cannot show that EGL, Zink, rendering, CUDA interoperation or a logical device would work.
- `matched_count` identifies the device by UUID; `E13b`'s further gates are not evaluated, and no outcome authorizes it or gate 3.

## Reproduction

```sh
# workstation
cd research/instance && python3 -B -m unittest test_run test_assess
bash job.sh stage NEWDIR f494aab           # transfer NEWDIR privately
# login node, in NEWDIR/instance, from a clean login shell
ACCOUNT="$ACCOUNT" bash job.sh submit      # builds ./probe, then submits once
# workstation, on the fetched job.log and out/ only
bash job.sh sanitize "$EXTRA_RE" job.log out
python3 -B assess.py out
```

The operator verifies the staged manifest before submission and after collection. Evidence is `job.log`, `out/run.json` and `out/e13a/result.json`. Probe stdout is embedded as parsed rows with its hash; the raw text is not kept, so the offline assessor cannot recheck that hash.

## Amendments

- 2026-12-30 01:26 EST, before any collection (clarification of the text, not of code or decision rules): the design said `device.py` was run once; that describes only discovery. The parent's second identity query before the arms is now documented under [design](#design).
