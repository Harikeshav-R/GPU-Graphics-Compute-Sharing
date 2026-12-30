# E19: device ownership and teardown after a synthetic creation, offline

2026-12-30. **Outcome: pass against the synthetic checks below, in one run of the final sources. A fake `vkCreateDevice` could succeed; queues were retrieved and five CUDA-launch commands resolved on that one invented device, then everything was torn down. No command was called, `eglInitialize` never succeeded, and nothing ran on a driver or GPU.** This is not a preregistration; the criteria were written during development, alongside the sources.

CPU only, in confined local containers, approved by the user for offline work only. No GPU, OSC session or contact, live Vulkan driver, DRM device, native CUDA, PTX, host installation or deployment. It takes up the [next step after E18](PLAN.md#e18-offline-queue-request), starting from commit `cdeb420`. [E16](PRIVATE-ZINK.md), [E17](OFFLINE-ZINK.md) and [E18](QUEUE-ZINK.md) files are read, not changed.

## Question

When creation succeeds with E18's request, does the one logical device own the retrieved queues and the CUDA command pointers, are incomplete results refused, and is the device destroyed exactly once before the instance?

## Contract

The E19 delta ([`mesa-e19.patch`](owner-zink/mesa-e19.patch), [`e19_cuda.h`](owner-zink/e19_cuda.h)) sits on E18's. E18's opt-in (`ZINK_E18_CUDA_QUEUE=1`), its refusals and E16's gate are unchanged.

**Before creation**, after E18's request is built and only when opted in: look up core `vkDestroyDevice` through `vkGetInstanceProcAddr`. If absent, make no creation call. The pointer is kept in a local of screen creation, only as a way to destroy a device whose own table lacks the command. It is not stored on the screen.

**After creation**, only when opted in, in order:

1. The device table must have `vkDestroyDevice`; otherwise destroy through the instance pointer and fail.
2. The device table must have `vkGetDeviceQueue`; otherwise fail.
3. Every retrieved queue must be non-null. Graphics and sparse must differ when their families differ, and the PTX queue must differ from both.
4. Resolve, through `vkGetDeviceProcAddr` on the screen's device and never through the instance, in this order: `vkCreateCudaModuleNV`, `vkCreateCudaFunctionNV`, `vkCmdCudaLaunchKernelNV`, `vkDestroyCudaModuleNV`, `vkDestroyCudaFunctionNV`. Stop at the first null. All five are published together or none. `vkGetCudaModuleCacheNV` is not requested: nothing here or in [E07](DOMAIN.md) uses it.

**Ownership.** `zink_screen` owns the device and, beside the queue handle, the five pointers (`screen->cuda`), valid only for that device. There are no file statics. The pointers are **resolved, not used**. No CUDA object, command pool, submission or synchronization exists.

**Failure teardown.** A failure after creation takes Zink's ordinary `fail:` path: one `vkDestroyDevice`, then the instance and the loader close. A missing table entry for destruction is the single case that uses the instance pointer. With the request unset, none of the E19 lookups or checks run.

## Primary sources

- [`VK_NV_cuda_kernel_launch` in the registry, v1.4.304](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/xml/vk.xml): provisional device extension, revision 2; six commands, module and function objects children of the device.
- [`vkGetDeviceProcAddr`](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/chapters/initialization.adoc): a command of an enabled device extension resolves non-null for a valid device; the pointer is usable only on that device or its children.
- [Device destruction and `vkGetDeviceQueue`](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/chapters/devsandqueues.adoc): child objects must be destroyed before the device.
- [CUDA module chapter](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/chapters/VK_NV_cuda_kernel_launch/module.adoc) (objects E19 does not create).
- [`zink_screen.c`, Mesa 24.2.8](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c): creation, `init_queue`, the `fail:` path and the calibrated-timestamp check.

These say what the specification requires and what this source tree does, not what an NVIDIA driver returns.

## Methods

| File | Role |
| --- | --- |
| [`e19_cuda.h`](owner-zink/e19_cuda.h), [`mesa-e19.patch`](owner-zink/mesa-e19.patch) | Resolver and Zink delta |
| [`test_cuda.c`](owner-zink/test_cuda.c) | Resolver unit test with sentinel pointers and two fake devices |
| [`e19_vk.c`](owner-zink/e19_vk.c), [`e19_synth.h`](owner-zink/e19_synth.h) | Fake Vulkan with successful creation and an ordered event log, over E18's |
| [`e19_seam_tail.h`](owner-zink/e19_seam_tail.h) | Appended to the staged copy of E17's seam |
| [`e19_e18_vk.c`](owner-zink/e19_e18_vk.c) | Fake for the E18 regression cases |
| [`e19_test.c`](owner-zink/e19_test.c) | 25 cases, one per process |
| [`verify.py`](owner-zink/verify.py), [`mutate.py`](owner-zink/mutate.py) | Replay of the recorded events, and its sensitivity check |
| [`run.sh`](owner-zink/run.sh) | Pins, confinement, stages, before/after checks |

**Artificial stop.** The fake advertises `VK_EXT_calibrated_timestamps` with only a monotonic time domain, no device domain. Zink's own calibrated-time check then fails after queue retrieval and command resolution, and ordinary teardown runs. This is a test input chosen to reach that path without a production hook, not a model of any driver. So an "accepted" case means ownership checks passed; no screen, context or rendering ever exists.

**Staged change to the E18 stage.** E19 requires an instance `vkDestroyDevice` before an opted-in creation, which E18's fake does not offer. The E18 stage therefore runs E18's unchanged test program and fake behind `e19_e18_vk.c` and the seam tail, which add that one entry point (never called: creation there still fails). It is not E18's harness byte for byte; [`seam.diff`](owner-zink/evidence/final/seam.diff) records the seam change. E18's sources and record are unmodified.

## Reproducing

Prerequisites as for [E18](QUEUE-ZINK.md#reproducing): the pinned image, the matching E16 output and the Mesa 24.2.8 archive. From the repository root, with absolute paths and an empty workspace outside the E16 output:

```sh
sh research/owner-zink/run.sh "$E16_OUTPUT" "$MESA_TARBALL" "$WORKSPACE"
```

`run.sh` itself replays the records and mutations. To replay the committed records alone:

```sh
python3 research/queue-zink/verify.py research/owner-zink/evidence/final/e18/cases.jsonl
python3 research/owner-zink/verify.py research/owner-zink/evidence/final/e19/cases.jsonl
python3 research/owner-zink/mutate.py research/owner-zink/evidence/final/e19/cases.jsonl
```

Do not change the repository during a run.

## Results (observed)

Evidence: [`owner-zink/evidence/final/`](owner-zink/evidence/final/), [anomalies](owner-zink/evidence/anomalies.txt), [`SHA256SUMS`](owner-zink/evidence/SHA256SUMS). Container image `sha256:93bf736d471358db9a5d80553506c13000880f0d2a7b134357482c70ecb9b470`. This was the first attempt with the final sources.

| Check | Result |
| --- | --- |
| Stages `actual`, `load`, `baseline`, `e18`, `e19`, `unit` | All exit 0; E16 output, candidate build, sources and repository status unchanged |
| Load controls on the real libraries | 10/10 arms |
| E17 baseline / E18 cases | 38/38 / 39/39; E18 replay 39 (3 off, 9 accepted, 27 refused) |
| E19 cases | 25/25; replay 25 |
| Replay mutations | 34/34 rejected |
| Unit, sanitized and optimized each | `test_queue` 974 checks, `test_cuda` 155 checks, 0 failures |

Real candidate `libgallium-24.2.8.so`: `ac2634c628b55e2455cb5b16ffc7b1075e2ebed5d91a5461b9f165715462062c`. `libEGL_mesa` and `libglapi` are byte-identical to E16's. Synthetic libraries are [separate builds](owner-zink/evidence/final/e19/synthetic.sha256).

### The 25 cases

| Cases | Injected input | Observed |
| --- | --- | --- |
| `off-basic`, `off-a100` | No request | Device created, no CUDA lookup or PTX queue, one destroy |
| `on-basic`, `on-a100`, `on-sparse-collision`, `on-repeat` | Request; family layouts; second initialization | Queues retrieved, five lookups in order, calibrated-time stop, one destroy; the repeat adds no loader or device activity |
| `missing-create-module`, `-create-function`, `-launch`, `-destroy-module`, `-destroy-function` | One command null | Lookups end at that name; one destroy |
| `null-queue-gfx`, `-sparse`, `-ptx` | Null queue | No CUDA lookup; one destroy |
| `alias-queue-gfx`, `alias-queue-sparse`, `alias-sparse-gfx` | PTX equals graphics or sparse; sparse equals graphics | No CUDA lookup; one destroy |
| `null-get-queue` | Table lacks `vkGetDeviceQueue` | No retrieval; one destroy |
| `no-destroy-table` | Table lacks `vkDestroyDevice` | Destroy through the instance pointer |
| `no-destroy-core` | Instance lacks `vkDestroyDevice` | No creation call |
| `create-error`, `create-error-stale`, `create-null-success` | Failed creation, failed with a handle written, success without a handle | No device lookup, retrieval or destroy |
| `refuse-feature`, `veto-uuid` | E18 refusal; E16 veto | No creation call |

In every case the instance was destroyed after any live device, and `eglInitialize` was refused.

**A100 family list, as synthetic input.** `on-a100` recorded queues from families 0 (graphics), 4 (sparse) and 2 (PTX). This says nothing about what the A100 driver accepts or returns.

### Independent reduction

A separate reviewer reduced the final [`e19/cases.jsonl`](owner-zink/evidence/final/e19/cases.jsonl) without running the verifier or relying on pass flags, and found no substantive blocker for the bounded synthetic ownership claim.

| Quantity | Count |
| --- | --- |
| Unique cases, each with zero file-descriptor delta | 25 |
| Consecutively numbered per-case events | 236 |
| Creation attempts / live devices produced | 22 / 19 |
| Destroyed through device dispatch / instance fallback | 18 / 1, each before instance destruction and loader close |
| Device-bearing events, all on the one token `D1` | 130 |
| CUDA lookups: non-null / null | 30 / 5 (35 total) |
| Bad arguments, wrong-route events | 0, 0 |

The shared-sparse collision case retrieved distinct queues `Q2.0` and `Q2.1`. The five missing-command cases stopped after one to five lookups. The distinct-family graphics/sparse alias recorded `Q0.0`, `Q0.0`, `Q2.0` and no CUDA lookup.

Its limits: integrated traces do not inspect stored screen fields; the repeat case's call depth rests on C checks inherited from [E17's program](offline-zink/e17_test.c), not on the JSON alone; there is one synthetic device per process; and there is no evidence about a real device, command execution, successful EGL or concurrency.

### Replay and its limits

`verify.py` checks each case's inputs against its name and compares the whole event stream with one derived from the contract, ignoring the C pass flags. The 34 mutations alter copies of accepted records (32 edits, plus a duplicated summary and a duplicated case). They show the replay's sensitivity, **not** that the production code or harness would catch a source fault. No source-mutant run (for example a statically cached or partly published table) is recorded.

**Pointer identity is shown in two separate, partial ways.** The integrated events record which fake function each lookup *returned*, identified by address; no command was called, and nothing reads `screen->cuda` afterwards, so what the patched Zink *stored* is not observed there. Stored values, all-or-nothing publication and separation between two devices are checked only in `test_cuda.c`, on the header with sentinel pointers. That the screen field is that output rests on the source.

### Superseded run

An earlier run with 24 E19 cases and 23/23 mutations passed all six stages. A review then asked for a graphics/sparse alias case, exact scenario input pins and address-derived function tokens, so it is [kept](owner-zink/evidence/superseded/run1/notes.txt) but is not evidence for the final sources. The real libraries' hashes did not change; test and replay sources did.

### Warnings

- The `e19` synthetic build printed one compiler warning, unused `obj_decoy` in the test fake. It was left so the sources stay as hashed. The intended never-handed-out decoy device is therefore not exercised.
- Synthetic stages print a Meson warning about two `va_driver_init`/`vdp_imp_device_create_x11` configuration variables. The real build printed no `warning:` line.
- `cases.stderr` holds Mesa and libEGL messages provoked by negative cases.

Full stage logs (excerpts are exported), ninja logs and the composed delta are not exported; `raw.sha256` lists raw-file hashes.

## Limits (inference and untested)

- **Inferred from source, not observed:** the pointers live exactly as long as `screen->dev`; no other path stores or calls them.
- Fake DRM and Vulkan on Linux arm64. Device creation, queue retrieval and command resolution are synthetic. **Queue retrieval is not from a driver.**
- A non-null pointer is not shown to be callable. No PTX, CUDA object, command recording, submission, synchronization with Zink's queue, rendering, concurrency, overlap or performance.
- The real libraries received load controls only; synthetic cases ran relinked copies. E16's [trust criteria](PRIVATE-ZINK.md#trust-model-and-acceptance-criteria-for-any-later-use) remain unmet.
- A translated-GL/Vulkan PTX route, **not** native CUDA sharing with OpenGL. Nothing about Ascend or its downstream Mesa.

## Recommendation

Stop adding synthetic driver-success coverage for now: more of it cannot show what a driver does. Prioritize readiness for a controlled GPU that is the only one visible, and write a **separate proposal, for approval**, for a CPU-run, instance-level preflight with no `VkDevice`, CUDA context or submission. It should check both CUDA-in-Graphics prerequisites (the CUDA Vulkan CIG attribute and `VK_NV_external_compute_queue`, [details](SUPPORT.md)) and the strict device gates before any hardware work. **No permission is granted by this record: no OSC contact and no GPU use.**
