# E15: can device selection fail before `VkDevice` creation?

2026-12-30. Source and documentation reading only. Nothing was built or run; no GPU, OSC session or new measurement. Frozen protocols and results are unchanged.

Labels: statements about code are upstream source at the linked tag unless marked **[Inference]** or **Unknown**.

## Decision

**C: there is no demonstrated guarantee on Ascend** that an application-owned renderer using Zink fails before creating a `VkDevice` on any but the assigned GPU. This is not evidence that any run used or accessed the wrong GPU. **[Inference]** Upstream Mesa's explicit DRM route is conditionally safe (below); the conditions are not established on Ascend, where the successful arms of the [E14](INSTANCE-RESULTS.md) job enumerated two NVIDIA devices for one assigned GPU.

## Required invariant

It must hold from before the process initializes any graphics or compute API:

1. Admit only a trusted, closed stack (loader, settings, layers, ICDs, EGL vendors, Mesa, application) in which every `VkDevice` creation path is covered.
2. **Every attempted** target, including each member of a `VkDeviceGroupDeviceCreateInfo` chained in `pNext`, is uniquely tied to the authorized GPU by UUID and DRM node, and is the same physical-device handle that was checked.
3. Abort before dispatch on any ambiguity.
4. No speculative device probes or retries.

A check at one `vkCreateDevice` call authorizes **that attempt**. It does not give **global** assurance about other callers, layers, the ICD, or whether instance creation touched another GPU.

## Pinned call graph: Mesa 24.2.8

`M` links below are tag `mesa-24.2.8`.

```text
eglGetPlatformDisplay(DEVICE, Mesa DRM EGLDevice) -> eglInitialize
  -> device_probe_device (render fd) -> dri2 screen -> kopper_init_screen (fd != -1)
  -> pipe_loader_drm_probe_fd -> zink_drm_create_screen (render major/minor)
  -> zink_internal_create_screen: instance -> choose_pdev -> zink_create_logical_device -> vkCreateDevice
```

- EGL: [platform_device.c L231-317](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_device.c#L231-317), [egl_dri2.c L926-929](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/egl_dri2.c#L926-929), [kopper.c L114-142](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/frontends/dri/kopper.c#L114-142), [pipe_loader_drm.c L142](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/auxiliary/pipe-loader/pipe_loader_drm.c#L142), [drm_helper.h L404-417](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/auxiliary/target-helpers/drm_helper.h#L404-417).
- Zink: [DRM screen L3742](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3742), [instance L3319](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3319), [selection L3346](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3346), [creation call L3429](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3429), [`CreateDevice` L2728-2771](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L2728-2771).
- Creation sites: a search of Gallium, EGL, GBM, the loader, GLX, Vulkan WSI and the device-select layer found this one Zink/EGL `vkCreateDevice` site. Lavapipe's `lvp_CreateDevice` is the driver side. This does not cover calls made by layers or ICDs.
- Other entries to the same site: [`zink_create_screen` L3696-3704](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3696-3704) (no fd, via [sw_helper.h L72-108](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/auxiliary/target-helpers/sw_helper.h#L72-108)).

## Evidence available before creation

- [`choose_pdev` L1701-1776](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1701-1776) with a DRM major/minor takes the **first** physical device whose [DRM render numbers match](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1658-1681); no match means no device creation.
- The matcher reads neither `hasRender` nor whether the DRM extension is advertised. **[Inference]** An unfilled structure cannot create a false match for the assigned node, but the specification [gives render numbers "if any"](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/chapters/devsandqueues.adoc?plain=1#L887-894), so invalid fields carry no guarantee. An ICD reporting the assigned numbers on another device would win if enumerated first.
- Zink applies no UUID, PCI or vendor check. A `GL_RENDERER` or UUID check in GL comes after creation: detection, not prevention.

So the match is not unconditional proof. It relies on truthful and unique DRM numbers from a trusted ICD, stable device nodes, a loader and layers that do not rewrite or substitute devices, and the intended EGL vendor. **Unknown:** the second Ascend device's reported DRM numbers. **[Inference]** A stale node with a reused minor after hot removal is a theoretical unhandled case.

## Path classification

Assumes override `zink` and no software variables unless the row says otherwise. "Matched or stop": any attempt is on the DRM-matched device.

| Path | Result | Evidence and condition |
| --- | --- | --- |
| Mesa DRM `EGLDevice`, match | Matched or stop | Call graph above |
| No match, or missing DRM properties; instance, stat or info failure | Stop before creation | [zink_screen.c L1701-1776](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1701-1776), [L3706-3765](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3706-3765) |
| Retry after DRM failure | Matched or stop | [Retries](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/eglapi.c#L699-716); see correction below |
| Failure after creation | A device already existed on the matched handle | [`KHR_external_memory_fd` check L3754](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3754); attempt is not success |
| `LIBGL_ALWAYS_SOFTWARE` or `D3D_ALWAYS_SOFTWARE` | **CPU device possible** | [L1703](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1703) overrides the DRM match; needs a visible CPU ICD |
| Software-labelled `EGLDevice` | **First enumerated device** | [platform_device.c L319-340](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_device.c#L319-340), [no-fd selection L1743-1757](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L1743-1757) |
| Surfaceless without explicit device | **Matched to a possibly unassigned node** | [platform_surfaceless.c L225-315](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_surfaceless.c#L225-315); its swrast fallback reaches first-device Zink only with `GALLIUM_DRIVER=zink` |
| X11, Wayland (including a default display resolving to them) | **First enumerated device**, not matched to the server or compositor GPU | With Zink both take the swrast loader path ([X11 L2029-2034](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_x11.c#L2029-2034), [Wayland L3027-3033](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_wayland.c#L3027-3033)), so the render screen [gets fd -1](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/egl_dri2.c#L926-929) even when a server or compositor fd exists. X11 with differing DRI3 fds can [also create a matched display-GPU screen](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/egl_dri2.c#L910-924); `LIBGL_KOPPER_DISABLE` sends X11 to the DRI3 (server fd) path instead |
| GBM | Matched to the application's node; creation precedes `eglInitialize` | [gbm_dri.c L329-338](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gbm/backends/dri/gbm_dri.c#L329-338); [software fallback](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gbm/backends/dri/gbm_dri.c#L1262-1275) can take first-device Zink with `GALLIUM_DRIVER=zink` |
| Override unset | Not the intended backend | [loader.c L701-725](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/loader/loader.c#L701-725) maps by driconf or PCI ID; setuid drops the override. Do not rely on this failing |
| GLVND explicit device | Routed to the owning vendor only | [libegl.c L274](https://gitlab.freedesktop.org/glvnd/libglvnd/-/blob/v1.3.4/src/EGL/libegl.c#L274). An NVIDIA-owned handle for the same node bypasses Zink; matching device numbers cannot identify the Mesa handle. **Unknown:** a reliable pre-initialization test |
| Cached display, reinitialization | Reuses the screen or reselects for the same device | [Display key](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/main/egldisplay.c#L250), [refcount](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/egl_dri2.c#L1028-1090). No static `VkDevice` or on-disk selection cache was found; the Mesa disk cache holds shader/pipeline data |

## Correction to the planned E15 wording

The [plan](PLAN.md#next-direction-after-e13r-and-e14) said `eglInitialize` retries in software and grouped that with first-device routes. That is too broad. For an assigned Mesa DRM device with the override and an ordinary clean environment (neither software variable set), the ForceSoftware retry [reopens the same device's primary node](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/egl/drivers/dri2/platform_device.c#L231-263), [maps it back to the render node](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_screen.c#L3706-3739) and stays DRM-matched, or fails. It never becomes the no-fd probe: at most two attempts on the same match. The first-device routes are the separate no-fd paths in the table.

## Downstream provenance

The recorded Ascend library is Mesa 24.2.8-**5**.el9_6. Its source was not found, so its delta from upstream is **Unknown**. A Rocky/Alma `-3` build was inspected only as a proxy: its spec declares three patches, whose targets did not include the selection files (checked by path, not by applying them). `-3` is not equivalent to `-5`. No conclusion here depends on whether RHEL builds NVK.

## Adversarial challenge and falsifiers

- "Explicit device is enough": no. The software device and an NVIDIA-owned handle are both explicit.
- "DRM match proves identity": no. First match wins and uniqueness is unchecked.
- "A layer can enforce it": not globally. Unmodified Zink creates the instance and [lists only validation layers](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.8/src/gallium/drivers/zink/zink_instance.py#L63-65), so the application cannot require one; a missing environment-requested layer [is logged and skipped](https://github.com/KhronosGroup/Vulkan-Loader/blob/v1.4.304/loader/loader_environment.c#L451-501). Devices created below a gate, direct ICD loading and driver-internal devices do not traverse it. The loader [unwraps device-group members](https://github.com/KhronosGroup/Vulkan-Loader/blob/v1.4.304/loader/loader.c#L4971-5000), so checking only `physicalDevice` is insufficient.
- "One visible GPU was checked in preflight": not enough; it must hold throughout the renderer's actual initialization, as an environmental property.
- **Not tested end to end:** NVIDIA and Mesa EGL vendors together, a Mesa handle, the override and successful instance creation. E14's Mesa-only selector was associated with instance failure (cause unproven).

Would falsify or narrow this: a `-5` patch changing Zink, EGL, loader or pipe-loader selection; a Mesa DRM display creating a device on a non-matching physical device; two devices reporting the assigned render numbers; a creation call outside `zink_screen.c` from a layer or ICD; a supported way for the application to require a layer on Zink's instance.

## Architectures compared

| Architecture | What is enforced before creation | Limits | Approval before use |
| --- | --- | --- | --- |
| 1. Stock Zink, explicit DRM | Matched or stop on that branch | Application cannot veto; depends on every condition above | New preregistration for any run |
| 2. Optional Vulkan layer | Each traversing call, only if actually loaded | **Not mediation**: may be absent, reordered, impersonated or bypassed | Layer |
| 3. Application-owned loader or interposer | Calls through that handle | Relies on unverified library-name binding; direct ICD and layers below escape | Explicit; it is a hook and likely conflicts with the no-hooks rule |
| 4. Private Zink final veto | Zink's own call, at the last point | Not other callers, layers or ICD; instance enumeration already happened | Private Mesa build |
| 5. Renderer-owned Vulkan device | The application's own call | Own calls only; rewrites rendering and drops the unmodified-GL goal | Separate proposal |

A single visible GPU is an environment, not a sixth code mechanism: it removes other identities rather than filtering them.

## Next

**Preferred (not yet asked):** seek the user's permission to ask OSC whether it can provide (a) one assigned GPU as the only one visible throughout Vulkan initialization, and (b) source provenance matching the installed downstream build. No contact has been made. Even with both, require no alternate ICD, CPU device or other path, the existing single-device gate, and a separate new proposal and approval before any run.

**Backup, design only:** a private Zink veto immediately before `CreateDevice` that requires the CUDA-supplied UUID, a DRM match only when advertised, no foreign `pNext` group member, and refusal when the expectation is absent. The compute-only queue, extension and feature must be added to that **same** device creation ([E12](SPLIT-RESULTS.md); Zink by itself does not supply them). It needs separate approval and does not give global assurance.

## Native objective retained

**[Inference]** Vulkan CUDA-in-Graphics is the one documented route found that could keep ordinary CUDA streams and launches beside a **Vulkan** renderer: an [external compute queue](https://github.com/KhronosGroup/Vulkan-Docs/blob/a90b847417076ab675abc2cbb582a930a6d5f770/chapters/VK_NV_external_compute_queue/VK_NV_external_compute_queue.adoc?plain=1#L9-L14) joined through [`cuCtxCreate`](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html#_CPPv411cuCtxCreateP9CUcontextP17CUctxCreateParamsj8CUdevice). Limits:

- **[Inference]** Ordinary-stream launch in such a context is not documented as restricted; that is not a guarantee. It is not [CIG stream capture](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html#_CPPv425cuStreamBeginCaptureToCig8CUstreamP24CUstreamCigCaptureParams), which records work into a command buffer.
- The preferred queue is a **graphics** queue and only a [scheduling hint](https://github.com/KhronosGroup/Vulkan-Docs/blob/a90b847417076ab675abc2cbb582a930a6d5f770/chapters/VK_NV_external_compute_queue/VK_NV_external_compute_queue.adoc?plain=1#L106-L112). This is not E07's compute-only route.
- No Linux support statement for CUDA Vulkan CIG was found (NVIDIA's [developer beta changelog](https://developer.nvidia.com/vulkan-driver), October 3rd, 2025 entry, lists the Vulkan extension for Linux 580.94.02; that is not a CUDA or production-driver statement). Nor is there a framework guarantee: CUDA Runtime [`cudaSetDevice` makes the primary context current](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-runtime-api/cuda_runtime_api/group__CUDART__DRIVER.html). Both gates were negative on the tested Ascend A100 ([support](SUPPORT.md)).
- A future comparison could add a non-primary context without CIG as an optional control, separating the join from merely leaving the primary context. It is not authorized or preregistered. Native OpenGL has no documented producer of the join data and stays a separate open target.
