# E18: requesting a compute-only CUDA-launch queue on Zink's device, offline

2026-12-30. **Outcome: pass against the listed criteria, in one confined run of the final sources. At the integrated boundary every fake `vkCreateDevice` call failed: no device was created, no queue retrieved, and nothing ran on a GPU.** This is not a preregistration; hypotheses and criteria were written during development, alongside the sources.

CPU only, in confined local containers, approved by the user for offline work only. No GPU, OSC session or contact, live Vulkan driver, native CUDA, PTX launch, host installation or deployment. Frozen records, [E16](PRIVATE-ZINK.md) output and [E17](OFFLINE-ZINK.md) sources are not modified. It takes up E17's [next step](OFFLINE-ZINK.md#next) and grants no permission to use a GPU.

## Question and hypotheses

Can the private Zink ask, at its single `vkCreateDevice` call, for a compute-only queue, `VK_NV_cuda_kernel_launch` and its feature on the **same logical device**, without weakening E16's gate?

Tested against fake DRM and Vulkan:

1. With no request, the create info is Zink's own and the E17 cases behave as recorded.
2. With a supported request, the single creation call carries exactly the additions in the contract below.
3. With an unsupported or malformed request, no creation call is made and nothing is retried or substituted.
4. The request relaxes no E16 refusal.

## Contract

**Opt-in.** `ZINK_E18_CUDA_QUEUE` unset: E16's create info is passed unchanged and no queue is retrieved. Exactly `1`: request. Any other value, including empty: refuse. This is an experiment switch, not a deployment setting.

**Placement.** The request is built before [E16's gate](private-zink/e16_gate.h) and creation still goes only through the unchanged `e16_create`. A refusal logs an error and returns no device. E18's physical-device queries therefore run before the gate's identity check; they are queries only.

**Refusals** when requested:

- Zink's own request is not the expected shape: one or two distinct families, one queue each, no flags or `pNext`; the first family has graphics, a second has sparse binding.
- `VkPhysicalDeviceVulkan12Features` is not present exactly once with `bufferDeviceAddress` true, or a buffer-device-address alias struct or the CUDA feature struct is already chained, or the chain exceeds 256 entries.
- The extension is not advertised exactly once at revision 2, or enumeration fails or changes count.
- A fresh feature query does not report `cudaKernelLaunchFeatures`.
- No usable compute-only family exists, or a count exceeds the helper's bounds.

**Additions** otherwise, leaving Zink's structures unmodified:

- The extension name once, after Zink's names (not repeated if already listed).
- The feature struct, set true, at the head of `pNext`; Zink's chain follows.
- One queue in the first family with compute, without graphics, that has a queue to spare. A separate queue entry uses index 0. If it is Zink's sparse family, that entry grows to two queues and index 1 is used; a saturated family is skipped in favor of a later one.
- All queues in the changed or added entry take the priority of Zink's first queue (0.0).

**Retrieval.** After a successful creation, the handle is retrieved with `vkGetDeviceQueue` on the same device and stored on the Zink screen. Nothing submits to it. No command pool, lock, synchronization, ownership transfer or export is provided.

**Buffer device address is project policy.** Requiring it is a conservative input requirement carried over from [E07](DOMAIN.md)'s kernel argument passing. It is not a dependency declared by the extension. Zink already enables the Vulkan 1.2 features the device reports; E18 neither adds nor alters it.

## Sources

- The extension is provisional, device-level, revision 2: [registry at v1.4.304](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/xml/vk.xml), [reference page](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_cuda_kernel_launch.html). The latest page lists a dependency (`VK_KHR_get_physical_device_properties2` or Vulkan 1.1) that the pinned registry does not; Zink's device meets it either way.
- One queue entry per family, queue count limits, priorities and the feature-struct exclusions are [device creation valid usage](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/chapters/devsandqueues.adoc).
- CUDA kernel launch is recorded on graphics or compute queues (same registry), so a compute-only family is legal.
- The build uses Mesa 24.2.8's bundled headers (1.3.289), where these types are in `vulkan_core.h` with no beta switch ([v1.4.304 equivalent](https://github.com/KhronosGroup/Vulkan-Headers/blob/v1.4.304/include/vulkan/vulkan_core.h)).
- Zink's family choice and device request are [`zink_screen.c` in Mesa 24.2.8](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c), as patched by E16. Mesa omits provisional commands from its generated dispatch; E18 uses none of them.
- Header declarations and Mesa's internals show what this source tree does, not what the specification guarantees or what a driver accepts.

**Header provenance correction.** The [E03 record](QUEUE.md) cites v1.4.304 `vulkan_beta.h` for the order of the CUDA-launch compute-capability fields. That file has no CUDA declarations; they are in `vulkan_core.h`. The field order it reports (minor first) and the by-name read are unaffected. The frozen record is not edited.

## Differences from the E07/E12 device

Those runs used [their own host](domain/host.cpp), not Zink. E18 does not reproduce their device.

| | E07/E12 | E18 request |
| --- | --- | --- |
| Graphics queues | 2 | 1 (Zink's) |
| Sparse queue | none | Zink's, if in another family |
| Priorities | 1.0 | 0.0 |
| Features and extensions | minimal set | Zink's full set plus CUDA launch |
| PTX family | first compute-only | first compute-only with a spare queue |

On the A100 family list in those records, Zink's code would take family 0 for graphics and 4 for sparse, and E18 family 2. That is inference from source and logs; Zink has not run there. No E07 or E12 timing result carries over, and [E11](BRIDGE-RESULTS.md) found no compression beside native OpenGL.

## Methods

| File | Role |
| --- | --- |
| [`e18_queue.h`](queue-zink/e18_queue.h) | Request construction and queue retrieval helper |
| [`mesa-e18.patch`](queue-zink/mesa-e18.patch) | Delta on the E16-patched Mesa tree |
| [`e18_vk.c`](queue-zink/e18_vk.c), [`e18_synth.h`](queue-zink/e18_synth.h) | E17's fake Vulkan, included unchanged, plus extension, feature, queue families and create-info record |
| [`e18_test.c`](queue-zink/e18_test.c) | Synthetic cases on E17's test program |
| [`test_queue.c`](queue-zink/test_queue.c) | Direct helper tests with fake dispatch |
| [`run.sh`](queue-zink/run.sh) | Pins, confinement, stages, before/after checks |
| [`verify.py`](queue-zink/verify.py) | Replay of the recorded create requests, outside the C assertions |

Stages, each answering a different question; their evidence is not to be combined:

| Stage | Binary | Checks |
| --- | --- | --- |
| actual | E16 build tree clone, amended with the E18 delta | It builds; only the delta's files change |
| load | those libraries | E17's mapping and early-refusal arms, with this build's hashes |
| baseline | separate synthetic rebuild, E17 fake and cases | Unrequested behavior |
| e18 | separate synthetic rebuild, E18 fake and cases | Refusals and the create info |
| unit | the header alone, sanitized and optimized | Construction, non-mutation, bounds, retrieval arguments |

The fake `vkCreateDevice` always fails. Retrieval on a created device is therefore exercised only by the unit tests, with sentinel handles.

| Real in this run | Synthetic or not exercised |
| --- | --- |
| The patched Mesa sources, compiled for Linux arm64 | DRM device, Vulkan loader and driver, every reported capability and queue family |
| The candidate libraries, loaded for the mapping and early-refusal arms (no DRM node) | `vkCreateDevice` and its arguments' acceptance |
| Production request code, run inside a separately recompiled, relinked Zink | A created device, queue handle (unit sentinels only), CUDA commands, PTX, rendering |

## Pass criteria

All from one `run.sh` run on the final sources.

- Pinned image, Mesa archive, E16 recipe, E16 output trees and E17 sources match; the clone matches before use.
- E16 output, the candidate build, sources and repository status are unchanged across the run.
- All five stages exit 0 under E17's confinement (no network or devices, capabilities dropped, no new privileges, read-only root).
- The rebuild replaces exactly the delta's files, removes none, logs no warning, rebuilds `zink_screen.c` and records `e18_queue.h` as its dependency.
- Load: all arms of E17's stage 1 pass on the new libraries.
- Baseline: exactly the recorded E17 case set, all passing.
- E18: exactly the case set listed in `run.sh`, all passing, including the exact creation-call count per case, and `verify.py` accepts its records.
- Unit: both builds pass with no Vulkan symbol or library linked.

The new library hashes are measured by the run, not known in advance. They identify the candidate and are not independent provenance.

## Reproducing

Prerequisites as for [E17](OFFLINE-ZINK.md#procedure), plus the pinned Mesa 24.2.8 archive. From the repository root, with absolute paths and an empty workspace outside the E16 output:

```sh
sh research/queue-zink/run.sh "$E16_OUTPUT" "$MESA_TARBALL" "$WORKSPACE"
```

The tree pins identify one particular E16 build; a rebuilt tree that differs is refused. Evidence is written to `WORKSPACE/evidence`. Do not change the repository while the run is in progress.

## Results

**Pass**, on the first attempt with the final sources. Evidence is in [`queue-zink/evidence/final/`](queue-zink/evidence/final/), with [anomalies](queue-zink/evidence/anomalies.txt) and [`SHA256SUMS`](queue-zink/evidence/SHA256SUMS).

- **Integrity:** all five stages exited 0; E16 output, candidate build, sources and repository status were unchanged. The E16 patch, gate and output were not edited, and creation still has the one route through `e16_create`.
- **Build:** of the three libraries only `libgallium` differs from E16's (`c4aec9f7523722b69d4e5491b347d97fdb64a55e71d5066b18f8d84fc716123a`); `libEGL_mesa` and `libglapi` are byte-identical. Synthetic libraries are separate builds with [their own hashes](queue-zink/evidence/final/e18/synthetic.sha256).
- **Load:** 10/10 arms. **Baseline:** 38/38 E17 cases.
- **E18:** 39/39 cases: 3 with the request unset and 9 accepted requests each made one failing fake creation call; 27 made none (19 E18 refusals, 3 earlier EGL or Zink refusals, 5 E16 gate vetoes).
- **Unit:** 974 checks, 0 failures, in each of the sanitized and optimized builds (one test program, not 974 cases).

**The observed A100 family list, as synthetic input.** The fake offered `(flags, count)` = `(0xf,16) (0xc,2) (0xe,8) (0x2c,5) (0x10c,1)`. The recorded request was one queue each in families 0 (graphics), 4 (sparse) and 2 (compute-only, index 0), all at priority 0.0, with the CUDA extension once and its feature set at the head of `pNext`. A separate collision case recorded two queues in the shared sparse family. Neither shows that the A100 driver accepts the request.

**Early refusal is not observed directly.** E18 refusals show no gate queries and no creation call, which is consistent with `e16_create` never being entered. No counter records entry into it; that placement rests on the source. An unset expected UUID, an E16 veto, also stops before any gate query.

### Independent replay

`verify.py` recomputes each queue layout from the recorded fake families and checks the recorded create arguments: 39 cases replayed, 3 off, 9 accepted, 27 refused. Separately, seven single mutations of temporary copies of the records (PTX queue on the graphics family, graphics flag on the chosen family, feature struct omitted, priority removed, wrong device, creation added to a refusal, record removed) were each rejected with exit 1. That tests the replay's sensitivity, not the production code or harness; the tracked evidence was unchanged.

Its limits: request, extension revision, feature, BDA and gate faults are not recorded, so case names stand for them; feature booleans other than CUDA and BDA are not compared; queue retrieval is absent from the records. Its author did not read the production code or witness assertions, but shared the written contract and saw a superseded run's record shape.

A separate independent review parsed the final records without rerunning anything and found no blockers: 39 unique passes, 12 creation attempts and 27 refusals, with all 26 recorded queue priorities zero. It noted that refusal causes and query depths are not reconstructed outside the test program's assertions.

### Source review correction

Before the integrated runs, static review found that the helper checked Zink's family indices and capacities but not their capabilities. Zink leaves the graphics index at 0 when no family has graphics, so a compute and sparse family with two queues would have been accepted. The helper now requires graphics on the first family and sparse binding on a second; the `no-graphics-family` case and unit checks cover it.

### Superseded runs

| Run | Reported | Why superseded |
| --- | --- | --- |
| 1 | All five stages exit 0 | The final status gate failed: this document was created in the repository during the run. The case-list checks after it did not run |
| 2 | 38/38 and 39/39, all final checks | Records held only counters; queue layout and features were asserted but not written out. Test telemetry and the replay step were then added |

Neither is evidence for the final sources. Synthetic stages print Meson reconfiguration warnings; the actual build logged no `warning:` line.

## Limits

- Fake DRM and Vulkan: nothing about real loader, layer or driver behavior, successful device creation, queue retrieval from a driver, or acceptance of the request.
- No PTX module or launch, no rendering, no synchronization with Zink's queue, no concurrency or overlap, no performance.
- The queue route is Vulkan PTX beside translated GL. It is **not** native CUDA sharing with OpenGL.
- Mapping checks are snapshots, not mediation; E16's [trust criteria](PRIVATE-ZINK.md#trust-model-and-acceptance-criteria-for-any-later-use) remain otherwise unmet.
- Linux arm64 build only: nothing about x86_64, Ascend or its downstream Mesa.
- A pass would not authorize a live run; that needs a new approved proposal.
