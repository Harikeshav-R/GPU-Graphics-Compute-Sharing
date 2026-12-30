# E13a, E13r and E13b — translated OpenGL on the system Mesa: results

Recorded 2026-12-30. Base revision `f494aabf83746576481a5ac05215fd29b9edb5e3` plus the then-uncommitted study files. The preregistrations [ZINK.md](ZINK.md) (E13a) and [TRANSLATED.md](TRANSLATED.md) (E13r, E13b) are frozen: their "no result exists" status lines describe them as submitted, and results are kept only here. Both list no amendments.

| Study | Result | Reached |
| --- | --- | --- |
| E13a | **`inconclusive`** | GPU identity and render node `pass`; no library verdict |
| E13r | discovery **`pass`**; run verdict **`hardware-gate-stop`** (`vk-instance`) | discovery and preflight passed |
| E13b | **no draw; gate 2 not established** | stopped in the hardware gate, before any EGL call |

Nothing here shows that Zink initializes or renders on this node, that CUDA and GL can reach one `VkDevice`, simultaneous execution, or performance. Gate 3 was not attempted and still needs separate approval. No install, private Mesa, or driver, system, layer or hook change was made.

## Evidence

Each study had one job: one non-MIG A100-PCIE-40GB, `debug-nextgen`, 5 min limit, no retry. RHEL 9.6, driver 580.95.05, Mesa 24.2.8-5.el9_6, libglvnd 1.3.4, Vulkan loader 1.4.304. Both jobs ended `COMPLETED 0:0` (1 s and 2 s), which says the job ran, not that a gate passed.

| | E13a | E13r / E13b |
| --- | --- | --- |
| Directory | [`zink/data/e13a-attempt1/`](zink/data/e13a-attempt1/) | [`translated/data/e13r-attempt1/`](translated/data/e13r-attempt1/) |
| Raw result | [`result.json`](zink/data/e13a-attempt1/out/result.json) | [`run.json`](translated/data/e13r-attempt1/out/run.json), [`probe.stdout`](translated/data/e13r-attempt1/out/probe.stdout), [discovery `result.json`](translated/data/e13r-attempt1/out/e13a/result.json) |
| Offline verdict | decided in the job | [`assessment.txt`](translated/data/e13r-attempt1/assessment.txt) |
| Job and submission | [`job.log`](zink/data/e13a-attempt1/job.log), [`presubmit.txt`](zink/data/e13a-attempt1/presubmit.txt), [`accounting.txt`](zink/data/e13a-attempt1/accounting.txt) | [`job.log`](translated/data/e13r-attempt1/job.log), [`presubmit.txt`](translated/data/e13r-attempt1/presubmit.txt), [`accounting.txt`](translated/data/e13r-attempt1/accounting.txt) |
| Integrity | [`manifest.sha256`](zink/data/e13a-attempt1/manifest.sha256), [`post.txt`](zink/data/e13a-attempt1/post.txt), [`SHA256SUMS`](zink/data/e13a-attempt1/SHA256SUMS), [`source.tar.gz`](zink/data/e13a-attempt1/source.tar.gz) | [`manifest.sha256`](translated/data/e13r-attempt1/manifest.sha256), [`post.txt`](translated/data/e13r-attempt1/post.txt), [`SHA256SUMS`](translated/data/e13r-attempt1/SHA256SUMS), [`source.tar.gz`](translated/data/e13r-attempt1/source.tar.gz) |
| Commands as run | [`commands.txt`](zink/data/e13a-attempt1/commands.txt) | [`commands.txt`](translated/data/e13r-attempt1/commands.txt) |

While writing this record, both `SHA256SUMS` files verified, the study sources in the repository matched the submitted manifests, and replaying `assess.py` reproduced `hardware-gate-stop` / `vk-instance`.

## E13a: inconclusive

**Compute node (the job).** Identity was verified and the assigned GPU's render node opened. All inventoried components were found, but 36 library names also existed in an `LD_LIBRARY_PATH` directory, so the frozen rule returned libraries `inconclusive` (`device=pass,libraries=inconclusive`), and `e13b_enabled=false`.

**Login node only, post hoc** ([`llp-posthoc.txt`](zink/data/e13a-attempt1/llp-posthoc.txt)). In a clean login shell, the directory holding those 36 names held `ELFCLASS32` copies. This was not observed on the compute node or inside the job. [Inference] A 64-bit loader skips such copies, so the collisions are not evidence of actual shadowing; absence of shadowing in that job is not established either. The E13a result is unchanged.

E13a's first-failure rule ended the E13 sequence in [the plan](PLAN.md#next-direction-after-e12). E13r was a new, separately preregistered decision about a different process environment, not a retry or a revision.

## E13r: discovery passed

The job environment had `LD_LIBRARY_PATH` set and no loader-selection variables. In a child with only `LD_LIBRARY_PATH` removed, the unchanged E13a methods returned `pass`: identity verified, device and libraries `pass`, no override variables, no shadowed names. Preflight also passed, including the NVIDIA ICD library (`/usr/lib64/libGLX_nvidia.so.580.95.05`, `nvidia-driver-libs`).

This covers presence, ownership and link-time dependencies of system libraries in a system-default child on one node. It does not describe the usual module environment or show that the libraries work.

## E13b: stopped at Vulkan instance creation

The probe ran without `LD_LIBRARY_PATH`, with `MESA_LOADER_DRIVER_OVERRIDE=zink`, `__EGL_VENDOR_LIBRARY_FILENAMES` naming only the system `50_mesa.json`, and `VK_DRIVER_FILES` naming only the system `nvidia_icd.x86_64.json`. CUDA saw one device and its render node matched. Then [`guard.cpp`](translated/guard.cpp)'s `vkCreateInstance` (API 1.2, no layers or extensions requested) did not return `VK_SUCCESS`:

```text
guard.stop=vk-instance
probe.result=fail
```

Not reached: physical-device enumeration, device UUID match, EGL, GL identity and rendering.

**Limitations.** The numeric `VkResult` was not retained and the probe wrote nothing to stderr, so **no cause is established**: not the driver, the ICD, a layer, either selector variable or the removed `LD_LIBRARY_PATH`. One node, job and environment. The stop does not show that Vulkan or Zink is unavailable on this system.

## Source correction: DRM is not required on every headless path

The [plan's gate 1](PLAN.md#next-direction-after-e12) states that both the surfaceless and device EGL platforms need a DRM device for hardware, and infers there is no headless hardware Zink through them without a render node. For the **device** platform that is too strong. In upstream Mesa 24.2.8 source:

- With `MESA_LOADER_DRIVER_OVERRIDE=zink` ([`eglapi.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/eglapi.c#L682-689)), the software-labelled `EGLDevice` ([`egldevice.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/egldevice.c#L302-386)) loads the `zink` driver with `fd=-1` and a kopper loader ([`platform_device.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_device.c#L318-338)).
- Kopper then probes Vulkan directly ([`kopper.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/frontends/dri/kopper.c#L130-141), [`pipe_loader_sw.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/auxiliary/pipe-loader/pipe_loader_sw.c#L237-258)), and Zink takes the **first** Vulkan physical device, rejecting a CPU one unless software rendering is forced ([`zink_screen.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1700-1764)). The "software" label on the `EGLDevice` therefore does not imply a CPU renderer.

The claim about a CPU device applies when software rendering is forced. The surfaceless claim is not challenged.

Hazards on that path: no UUID or DRM filter selects the GPU ([E14](INSTANCE-RESULTS.md) later enumerated two NVIDIA devices in a one-GPU allocation), and a failed Zink initialization can be [retried in software](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/eglapi.c#L699-716), so a successful `eglInitialize` proves nothing. This is **source reading only**: nothing was run, RHEL downstream patches and NVIDIA Vulkan behaviour without DRM are unverified, and no study used this route. It changes no E13a or E13r decision, and it would not by itself avoid a Vulkan instance failure.

## Privacy

Evidence holds no GPU UUID, PCI address, device node or minor, job or user identifier, or private path; accounts, login, remote directory and job IDs are replaced or withheld. A pattern scan of both data directories for UUID, PCI-address, render-node and user-path forms found no match. Private stderr logs and the built probe stay on the cluster. System library paths and package versions are retained.

## Reproduction

The exact commands, with private values replaced, are the two `commands.txt` files above; unit-test and staging steps are in [ZINK.md](ZINK.md#reproduction) and [TRANSLATED.md](TRANSLATED.md#reproduction). The offline verdict replays without a cluster:

```sh
cd research/translated
python3 -B assess.py data/e13r-attempt1/out
```

Both one-attempt budgets are spent; these commands do not authorize another submission.

## Follow-up: E14

A separate study of Vulkan instance creation and enumeration only has since run: [E14 results](INSTANCE-RESULTS.md) ([preregistration](INSTANCE.md)). Its verdict is `selector-associated-loss`, an association that does not prove the cause of the E13r stop, and no arm met the exactly-one-device gate. E13b stays unentered. E14 does not revise E13a or E13r.
