# E13r / E13b — translated OpenGL on the system Mesa: repeated discovery, then one hardware draw

**Status: preregistration. No job has run and no result exists.** Written 2026-12-30. Base revision `f494aabf83746576481a5ac05215fd29b9edb5e3`; local changes: the frozen E13a record and code ([ZINK.md](ZINK.md), `zink/`, unchanged), this record and `translated/`. The user approved one bounded GPU job. Decision rules do not change after collection; any earlier change is listed under [amendments](#amendments).

## Why a new study

[E13a](ZINK.md) is **Inconclusive** and stays so. Its frozen rule withheld a library verdict because 36 inventoried names also existed in an `LD_LIBRARY_PATH` directory. A post-hoc check on a login node, not the compute node ([`llp-posthoc.txt`](zink/data/e13a-attempt1/llp-posthoc.txt)), found that directory's copies to be 32-bit (`ELFCLASS32`). [Inference] A 64-bit loader would skip them, so the collision is not evidence of actual shadowing; neither is its absence established for that job. Nothing here revises E13a, and E13a ended the E13 sequence that [the plan](PLAN.md#next-direction-after-e12) described. E13r is a new, separately recorded decision that asks about a different process environment.

## Questions

1. **E13r (system environment).** In a child process without `LD_LIBRARY_PATH`, do the unchanged E13a methods decide `pass` on the existing system libraries?
2. **E13b (hardware draw), only after 1 and every preflight gate.** In an application-owned headless EGL context on those libraries, does desktop GL run on Zink on the CUDA-visible A100 and return the exact expected pixels?

No outcome shows simultaneous execution, that CUDA programs run unchanged, that CUDA and GL can reach the same `VkDevice`, or anything about performance. Gate 3 (same-device compute-only queue) is not attempted and **needs separate approval**, whatever the outcome.

## Design

One job, `debug-nextgen`, one node, one task, 4 CPUs, one non-MIG GPU, five minutes, **one attempt, no retry**. Gates run in order and **the first failure stops the run**. No install, private Mesa, driver or system change, added, removed or disabled loader layer, hook, Vulkan logical device in our code, CUDA-in-Graphics use, PTX launch or timing. Scheduler variables, `CUDA_VISIBLE_DEVICES` and site monitoring are left as Slurm set them; no module is loaded in the job.

`./probe` is built on a login node ([`build.sh`](translated/build.sh): system `g++`, C++17, `cuda/12.6.2` headers and link stub, no run path) by `job.sh submit`, which records its hash before marking the attempt. A failed build does not spend the attempt. The trust boundary for the allocation and `BASH_ENV` is that of [E13a](ZINK.md#design); `submit` additionally refuses graphics-loader variables.

Time limits: discovery 100 s, probe 90 s, `run.py` 240 s overall, job 5 min; each GL fence wait 10 s. EGL initialization is bounded only by the probe limit.

### Stages

| Stage | Program | Action | Stops when |
| --- | --- | --- | --- |
| integrity | [`run.py`](translated/run.py) | E13a files match [attempt 1's manifest](zink/data/e13a-attempt1/manifest.sha256); probe matches its login-build hash | any mismatch |
| discovery (E13r) | `run.py` → frozen `zink/run.py` | E13a inventory with **only** `LD_LIBRARY_PATH` removed from the job environment | decision is not `pass`, or no complete result |
| preflight | `run.py` | identity verified; device and libraries `pass`; trusted `/usr/share/glvnd/egl_vendor.d/50_mesa.json` and `/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json`; no preload or loader-selection variable (below); `CUDA_VISIBLE_DEVICES` set; the NVIDIA ICD library is trusted (below); render major/minor re-derived by E13a's identity gates | any fails |
| hardware gate | [`guard.cpp`](translated/guard.cpp) | before any EGL call: one CUDA device whose sysfs render node is the assigned one; a Vulkan instance (no `VkDevice`) enumerating **exactly one** physical device: NVIDIA proprietary, not CPU, A100, UUID equal to CUDA's, DRM render numbers equal if advertised | any fails |
| EGL initialization | [`render.cpp`](translated/render.cpp) | the one non-software `EGL_EXT_platform_device` device with that render node; Mesa EGL; core GL 3.3 context made current without a surface | any step fails |
| GL identity | `render.cpp` | before any draw: renderer is Zink on NVIDIA proprietary, Mesa vendor and version, `GL_EXT_memory_object`, `GL_DEVICE_UUID_EXT` equal to CUDA's | any fails |
| correctness | `render.cpp` | clear a 64×64 RGBA8 framebuffer, draw one triangle with built-in shaders, read pixels | any pixel differs, GL error, or wait expires |

**System environment.** `job.sh` starts `run.py` itself with `env -u LD_LIBRARY_PATH`, passing only whether the job environment had it (`run.json`'s `ld_library_path_was_set`). Discovery, render-node re-derivation, the ICD check and the probe therefore all run without it; `run.py` stops (`parent-library-path-set`) if it still has it.

**ICD library trust.** E13a checks the ICD manifest, not the library it names. Before launch, the `library_path` of the NVIDIA manifest must be absolute, resolve to `/usr/lib64/libGLX_nvidia.so*`, pass the frozen inventory's file inspection (trusted path, root-owned, not group- or world-writable) and have only such parent directories. The owning RPM, if any, is recorded but not required, as a driver installed outside RPM has none. `run.json`'s `icd_library` holds the result; failure is `nvidia-icd-library-untrusted`.

**Inherited selection is rejected, not cleared.** `submit` and preflight stop on `LD_PRELOAD`, `LD_AUDIT` or any variable starting `VK_`, `__VK_`, `__EGL_`, `__GLX_`, `__NV_`, `EGL_`, `MESA_`, `GALLIUM_`, `LIBGL_`, `GBM_`, `ZINK_` or `DRI_`, which includes `DRI_PRIME` and `__NV_PRIME_RENDER_OFFLOAD`. The probe checks its own explicit list again, including those two, before any API call.

The probe's environment is `run.py`'s plus `MESA_LOADER_DRIVER_OVERRIDE=zink`, `__EGL_VENDOR_LIBRARY_FILENAMES` and `VK_DRIVER_FILES` set to the two manifests above. These are process-local selections of installed system components. `LIBGL_ALWAYS_SOFTWARE` is never set. There is no fallback to another device, driver or platform.

Mesa 24.2.8 can retry a failed EGL initialization [in software](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/eglapi.c#L699-716), so a successful `eglInitialize` proves nothing; only the GL identity gate establishes hardware Zink.

### Expected pixels

| Readback | Pixel (origin bottom-left) | Expected RGBA |
| --- | --- | --- |
| after clear | 32,24 | `17,34,51,255` |
| inside triangle | 32,24 | `204,153,102,255` |
| outside triangle | 4,4 | `17,34,51,255` |

Negative control: the interior readback compared against the clear colour must not match (`negative_match=false`). It shows the comparator can reject, not that the whole rendering path is correct beyond these samples.

### Expected probe output

A passing `out/probe.stdout` is exactly these lines in this order and exit status 0. `0|1` values are informational; `…` varies.

```text
guard.args=ok
guard.env=ok
guard.cuda_device_count=1
guard.cuda_uuid=obtained
guard.pci_vendor=nvidia
guard.render_node=match
guard.vk_device_count=1
guard.vk_vendor_nvidia=1
guard.vk_driver_nvidia_proprietary=1
guard.vk_device_non_cpu=1
guard.vk_model_a100=1
guard.vk_uuid_match=1
guard.vk_drm=match|not-advertised
guard.vk_external_memory_fd=0|1
guard.vk_compute_only_family=0|1
guard.vk_nv_cuda_kernel_launch=0|1
guard.selection=pass
render.egl_devices=…
render.egl_device_matches=1
render.egl_vendor=Mesa Project
render.egl_version=…
render.gl_vendor=Mesa
render.gl_renderer=zink Vulkan …(…A100… (NVIDIA_PROPRIETARY))
render.gl_version=…Mesa …
render.gl_ext_memory_object=true
render.gl_ext_memory_object_fd=true|false
render.uuid_match=true
render.clear_expected=17,34,51,255
render.clear_actual=17,34,51,255
render.inside_xy=32,24
render.inside_expected=204,153,102,255
render.inside_actual=204,153,102,255
render.outside_xy=4,4
render.outside_expected=17,34,51,255
render.outside_actual=17,34,51,255
render.negative_expected=17,34,51,255
render.negative_match=false
render.status=pass
probe.result=pass
```

A stopped probe ends early with exit status 1: a guard stop as `guard.stop=<reason>`, `probe.result=fail` (usage errors exit 2; `guard.env_bad=<name>` precedes an environment stop); a render stop as `render.fail=<token>`, `render.status=fail`, `probe.stop=render`, `probe.result=fail`.

## Evidence

Fetch only `job.log` and `out/`: `out/run.json` (stage, outcome, reason, gate records, hashes of the stage manifest, probe, discovery result and probe output), `out/e13a/result.json` (frozen E13a schema) and `out/probe.stdout` (withheld if it matches an identifier pattern). `job.log` adds revision, staged and probe hashes, OS, kernel, Python and package versions and which loader variables are set. Raw stderr stays private; only its size is recorded. No UUID, PCI address, device node or minor, private path, job or user identifier enters the evidence.

## Decision

[`assess.py`](translated/assess.py) `EVIDENCE_DIR` recomputes the verdict offline from the three files in `out/`. It rechecks hashes, line order, exit status, identity strings and pixel values rather than trusting `outcome` or `probe.result`. `run.json`'s `probe-exit-zero` is not by itself a pass. The first matching row is the verdict:

| Verdict | Condition | Meaning |
| --- | --- | --- |
| `inconclusive` | record absent, malformed, hash mismatch, `incomplete`, integrity stop, timeout, signal, withheld output, self-contradiction, probe usage or internal error, or expired GL wait | nothing concluded about the gate reached; earlier completed gates keep their status |
| `inconclusive`, reason `discovery-inconclusive` | E13a methods decide `inconclusive` in the system environment | stop at gate 1; nothing concluded about the system libraries; no graphics API initialized |
| `discovery-stop`, reason `discovery-missing` or `discovery-denied` | E13a methods decide `missing` or `denied` there | stop at gate 1; E13r did not pass; no graphics API initialized |
| `preflight-stop` | a launch gate failed | E13r discovery passed; probe not launched |
| `hardware-gate-stop` | `guard.stop` | required device selection not established; no EGL call made |
| `egl-init-failed` | `render.fail=egl_*` | no current Mesa EGL context on the assigned device |
| `gl-identity-failed` | renderer, vendor, extension or UUID gate | context is not shown to be Zink on the assigned GPU (includes software fallback); nothing drawn |
| `correctness-failed` | framebuffer, shader, GL error, readback or negative-control failure | hardware Zink identified but the known answer was not produced |
| `pass` | all lines and exit status as above | gate 2 holds for this node, driver, Mesa build and job: a tiny desktop-GL draw ran on hardware Zink |

`guard.stop` includes operational errors such as a failing CUDA or Vulkan call, so it does not always mean a mismatched GPU; the reason is reported. A wait that expires is inconclusive for correctness but still stops the run. No outcome enables gate 3 (`gate3_enabled` is always false).

## Limits

- One node, job, driver and Mesa build. Removing `LD_LIBRARY_PATH` describes a system-default child, not the usual module environment an application may run in.
- E13a's inventory covers presence, ownership and link-time dependencies. Installed implicit Vulkan layers are neither inventoried nor disabled; they can affect instance enumeration and Zink.
- The Vulkan instance check and Zink's own device selection are separate calls. Exactly one enumerated device and the GL UUID check make a wrong-GPU draw detectable; the latter runs after Mesa has already created its `VkDevice`.
- Two sampled pixels of one triangle are a smoke test, not GL conformance or parity with NVIDIA GL.
- Translated GL is a different backend from native NVIDIA OpenGL.
- **Untested alternative, not used.** Source reading of Mesa 24.2.8 indicates that Zink can also run on the software `EGLDevice` with [no DRM node](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_device.c#L318-338), taking the [first Vulkan device](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1700-1764). Nothing was run; RHEL patches and runtime behaviour are unknown. E13b uses only the DRM device path, so its failure says nothing about that route, X servers or VirtualGL.

Other references: [`EGL_EXT_platform_device`](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_platform_device.txt), [`EGL_EXT_device_drm_render_node`](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_device_drm_render_node.txt), [Zink requirements](https://docs.mesa3d.org/drivers/zink.html).

## Reproduction

```sh
# workstation
cd research/translated && python3 -B -m unittest test_run test_assess
bash job.sh stage NEWDIR f494aabf83746576481a5ac05215fd29b9edb5e3   # transfer NEWDIR privately
# login node, in NEWDIR/translated, from a clean login shell
ACCOUNT="$ACCOUNT" bash job.sh submit      # builds ./probe, then submits once
# workstation, on the fetched job.log and out/ only
bash job.sh sanitize "$EXTRA_RE" job.log out
python3 -B assess.py out
```

The operator verifies the staged manifest, which includes this record and `assess.py`, before submission and after collection.

## Amendments

None.
