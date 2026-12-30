# E17: offline loader provenance and synthetic initialization failures

2026-12-30. **Outcome: every listed check passed in one confined run of the final sources. No case initialized successfully, nothing ran on a GPU and no runtime authorization follows.**

CPU only, in confined local containers. No GPU, OSC session, Docker device, host installation, queue integration or gate change. Frozen records and the [E16](PRIVATE-ZINK.md) output are not modified. This takes up E16's [next step](PRIVATE-ZINK.md#next) and grants no permission to use a GPU.

## Questions and scope

1. Can the private EGL vendor, Gallium and dispatch libraries be identified as the mapped ones **before** a display is created or initialized?
2. Does the patched EGL and Zink control flow refuse, without retry, on each tested bad input?

The two stages answer these with different binaries, and their evidence must not be combined.

| | Stage 1: load provenance | Stage 2: synthetic failures |
| --- | --- | --- |
| Libraries | The **actual E16 build**, unaltered and hash-checked | A **separate recompilation** in a clone of the E16 build tree |
| DRM and Vulkan | System libdrm with no DRM node; no substitution | Both replaced by test code |
| Supports | Mapping identity and early refusal of the E16 binaries | Control flow of the patched source |

In stage 2, four translation units (`egldevice.c`, `platform_device.c`, `loader.c`, `zink_screen.c`) are moved aside unchanged and included by wrappers that rename selected calls at compile time. Only DRM-facing calls (including node `open`/`stat`/`fstat` and the sysfs read) and Vulkan library loading are substituted. A test helper, `libe17synth.so`, supplies them. The private libraries are relinked against it, so their hashes differ from E16's. Nothing is wrapped at link or run time and no test switch is added to the tracked E16 patch.

The synthetic device is one invented NVIDIA PCI device. Its "nodes" are memory file descriptors that report DRM character-device numbers. The fake `vkCreateDevice` always fails.

## Files

| File | Role |
| --- | --- |
| [`run.sh`](offline-zink/run.sh), [`preflight.sh`](offline-zink/preflight.sh) | Input pins, confinement, the two stages, before/after checks |
| [`e17_maps.h`](offline-zink/e17_maps.h) | Mapping identity check shared by both probes |
| [`load.sh`](offline-zink/load.sh), [`load_probe.c`](offline-zink/load_probe.c) | Stage 1 arms |
| [`build-synthetic.sh`](offline-zink/build-synthetic.sh), [`wrap.sh`](offline-zink/wrap.sh), [`e17_seam.h`](offline-zink/e17_seam.h) | Stage 2 build and boundary audit |
| [`e17_synth.h`](offline-zink/e17_synth.h), [`e17_drm.c`](offline-zink/e17_drm.c), [`e17_vk.c`](offline-zink/e17_vk.c) | Synthetic DRM and Vulkan |
| [`cases.sh`](offline-zink/cases.sh), [`e17_test.c`](offline-zink/e17_test.c) | Stage 2 cases |

## Pass criteria

All of the following, from one run of `run.sh` on the final sources.

**Run integrity**

- E16 installed libraries and vendor manifest match the [E16 hashes](PRIVATE-ZINK.md#evidence); the installed, source, input and build-used trees match the pinned digests, both in the original and in the clone before use.
- The E16 output is unchanged and the E17 sources are unchanged across the run.
- Each stage runs in the pinned toolchain image with no network, devices or added capabilities, all capabilities dropped, no new privileges and a read-only root and E16 mount; `preflight.sh` passes and both stages exit 0.

**Mapping check** (`e17_maps`)

- The private `libEGL_mesa`, `libgallium` and `libglapi` under the chosen prefix, and the system `libEGL.so.1` and `libGLdispatch.so.0`, are each mapped with the expected path, device and inode.
- `libe17synth.so` is mapped in stage 2 and only there.
- No other EGL, GL, Gallium, GBM, LLVM, DRI driver or Vulkan library is mapped.
- It runs after vendor loading and before any display call. The system frontend hashes are recorded, not pinned.

**Stage 1** (one fresh process per arm, explicit environment)

| Arms | Required |
| --- | --- |
| default, surfaceless, each also with forced software; surfaceless with Zink override | Mapping check passes; `eglInitialize` fails with `EGL_NOT_INITIALIZED` twice; mapping check still passes |
| no-devices | Device query reports zero; the synthetic form of the check refuses |
| bad-device | No display; `EGL_BAD_PARAMETER` |
| missing and empty vendor manifest | No client extensions, no private library, no display |
| system vendor | Substitution is visible and the check refuses it before any display call |

**Stage 2 build**

- The wrapped production sources are byte-identical to E16's.
- No wrapped object references a boundary call that its seam renames, and each references the seam.
- Both relinked driver libraries need `libe17synth.so`; it imports no `vk*` symbol.

**Stage 2 cases.** 38 cases, one fresh process each. Each asserts `eglInitialize` failure with `EGL_NOT_INITIALIZED` (the no-device case asserts an empty device list instead), exact counts of render-node opens, Vulkan loads and closes, instance creations and destructions, enumeration calls, gate property and extension queries and `vkCreateDevice` calls, and zero primary-node opens, device-group requests and unexpected fake calls. The mapping check runs before the display and again after initialization.

| Group | Deepest point allowed |
| --- | --- |
| Default display, surfaceless, `LIBGL_ALWAYS_SOFTWARE`, no DRM device | Refused in EGL: nothing opened |
| Empty or D3D software variable, no override, failed open | Node open attempted; no Vulkan |
| Failed instance creation | No enumeration, no destruction of the invalid handle |
| Zero or plural devices, CPU device, late plural or swapped handle | No `vkCreateDevice` |
| Missing or malformed UUID or device-number expectations, fd/expectation mismatch | Refused before gate property queries |
| Missing DRM extension; wrong UUID, vendor, driver, name, type or DRM render numbers | No `vkCreateDevice` |
| Matching identity | Exactly one `vkCreateDevice`, on the sole expected handle, failing with `VK_ERROR_INITIALIZATION_FAILED` |
| Repeated initialization | Exact totals: the screen latch is spent by software refusal, Vulkan attempts and refusals, and not by a failed open |

The change in open descriptor count is recorded, not asserted.

## Procedure

Prerequisites: macOS on arm64 (APFS cloning and `shasum`), Docker, the local E16 toolchain image named in `run.sh`, and an E16 output directory from the [E16 build](PRIVATE-ZINK.md#methods). The tree pins identify that particular build; a rebuilt tree that differs is refused. The image is never pulled.

From the repository root, with `E16_OUTPUT` the absolute E16 output directory and `WORKSPACE` an existing empty absolute directory outside it:

```sh
sh research/offline-zink/run.sh "$E16_OUTPUT" "$WORKSPACE"
```

The script clones the E16 output into `WORKSPACE/out` and writes logs, confinement records, pins, source hashes, synthetic artifact hashes, case records and stage status to `WORKSPACE/evidence`. A nonzero exit is a failed run. The synthetic stage still runs after a stage 1 failure so that both are recorded.

## Review corrections before the final run

Static review of intermediate revisions led to these changes. None of them is a result.

- Counters were read in the same unsequenced expression as `eglInitialize`, so zero-depth cases could pass falsely; the statements are now separate.
- Primary-node opens were not counted, hiding a software retry; they must now be zero.
- Swapped-handle and missing-extension refusals had identical counts; late extension queries are now counted and queries on a swapped handle are rejected.
- The fd and path identities always agreed; a case now changes only the fd's number, so a path-based check cannot pass it.
- A failed case listing could shorten the run silently; its status is now checked.
- The source and build trees were compared only with themselves; explicit digests are now pinned.
- The mapping check verified only the frontend's directory; it now verifies file identity. A probe comment that overstated what a snapshot shows was narrowed.
- Two earlier runs used sources that later changed; see [superseded runs](#superseded-runs).

## Limits

- Mapping checks are snapshots of one process. They do not show a transient load and unload, file contents (hashed separately) or what a later call might load.
- The check is made by test probes. No launcher or runtime applies it, and vendor selection still comes from the environment.
- Stage 2 exercises recompiled and relinked libraries against invented answers. It cannot establish successful initialization, rendering, device creation, real loader, layer, ICD or driver behaviour, or descriptor cleanup.
- The master-fd route is not tested. Calls outside the substituted set are covered only as far as the object audit and traps reach.
- Linux arm64 only: nothing about x86_64, Ascend or its downstream Mesa delta, overlap or performance.
- The input pins cover the installed, patched-source and input trees and the build files selected by the `build-used` filter in `run.sh`. This is not a hermetic check of every file a build might read; the whole build tree digest is only recorded and checked unchanged.
- Both stages say nothing about the cause of [E14](INSTANCE-RESULTS.md)'s instance failure, which stays unexplained.
- The E16 [trust criteria](PRIVATE-ZINK.md#trust-model-and-acceptance-criteria-for-any-later-use) for later use remain otherwise unmet.

## Outcome

**Pass** against the criteria above. The evidence is in [`offline-zink/evidence/final/`](offline-zink/evidence/final/), with [anomalies](offline-zink/evidence/anomalies.txt) and [`SHA256SUMS`](offline-zink/evidence/SHA256SUMS) over the tracked files. These criteria were written up from the scripts and reviews during development; this is not a preregistration.

- **Integrity:** the current sources match the recorded [`sources.sha256`](offline-zink/evidence/final/sources.sha256) (itself `d792f506d0840915d7f597dbd6bf2d0abad7df300b44008b386d74fb60043c9b`). The E16 digests before, in the clone and after are identical. Both stages exited 0 under the recorded confinement.
- **Stage 1:** 10/10 arms passed on the actual E16 libraries: seven private-vendor arms, the missing and empty manifest controls, and the system-vendor substitution control. In the last one the check reported the competing system libraries and refused.
- **Stage 2:** 38/38 cases passed against the separate synthetic build. The boundary audit found no leaked call, and the helper imports no `vk*` symbol.

**Attempted creation versus repeats.** Three cases (`match`, `repeat-after-create`, `latch-unspent-by-open-failure`) each made exactly one fake `vkCreateDevice` call, which returned the failure sentinel; the other 35 made none. In `repeat-after-create` the second `eglInitialize` adds a render-node open but no Vulkan load or second creation call. Mesa prints the same `VK_ERROR_INITIALIZATION_FAILED` text for a gate refusal and for the fake's failure, so only the counters show whether creation was attempted.

**Recorded, not asserted:** the descriptor count was unchanged in the 37 cases that report it; `no-drm-device` returns before that measurement.

**Relinking:** the synthetic `libEGL_mesa`, `libgallium` and also `libglapi` need `libe17synth.so`. Their hashes are in [`synthetic.sha256`](offline-zink/evidence/final/synthetic.sha256) and are not the E16 libraries.

### Superseded runs

Kept as history in [`offline-zink/evidence/superseded/`](offline-zink/evidence/superseded/); neither is evidence for the current sources.

| Run | Reported | Why superseded |
| --- | --- | --- |
| 1 | 10/10 load arms, 37/37 cases | Review then found blockers in the synthetic sources; those source bytes are not preserved, only their hashes |
| 2 | 37/37 cases after the first fixes | The mapping check, load probe, run and preflight scripts and synthetic sources changed afterwards |

The load stage was also run by hand twice during development without saved logs. Host repository status was compared around the final run only. The full Meson/Ninja log is not exported; [`audit.txt`](offline-zink/evidence/final/audit.txt) records its hash.

## Next

Recommended, **and needing separate approval**: offline-only work on requesting a compute-only queue, the CUDA-launch extension and its feature on the **same logical device** that Zink creates, with synthetic checks at the `vkCreateDevice` boundary, including refusals when any of them is absent. No GPU, no relaxation of the E16 gate or E13b's device gate, and no live authorization. This would concern a Vulkan compute-only PTX route under translated GL; it is **not** native CUDA sharing and would measure no overlap.
