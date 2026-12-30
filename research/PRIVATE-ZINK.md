# E16: private Mesa Zink singleton gate, built and tested offline

2026-12-30. **Outcome: the private build and the CPU gate tests pass offline. No patched library was loaded or run, so there is no runtime assurance.**

The user approved private Mesa/Zink development with offline CPU testing only. No GPU, OSC session, Vulkan or EGL initialization, host installation, queue integration or gate change. Frozen protocols, harnesses and results are unchanged.

**Contact correction.** The user has forbidden contacting OSC. This withdraws the preferred next step recorded in [E15](SELECTION.md#next); E15's findings stand.

## Proposal

[E15](SELECTION.md) found no demonstrated guarantee that stock Zink fails before `vkCreateDevice` on anything but the assigned GPU. Its backup design was a private veto at that call. E16 implements it locally against Mesa 24.2.8. It strengthens the existing E13b single-device gate and does not replace or relax it, and it does not authorize a run.

## Tracked recipe

| File | Role |
| --- | --- |
| [`e16_gate.h`](private-zink/e16_gate.h) | Header-only C11 gate around `vkCreateDevice` (Vulkan headers and libc) |
| [`mesa.patch`](private-zink/mesa.patch) | Routes Zink's creation call through the gate and removes fallbacks |
| [`test_gate.c`](private-zink/test_gate.c) | CPU tests with a fabricated dispatch table |
| [`build.sh`](private-zink/build.sh), [`Containerfile`](private-zink/Containerfile) | Verified-source, compile-only build |
| [`toolchain.txt`](private-zink/toolchain.txt) | Package versions recorded from the built image |

## What the change does

Gate, immediately before creation. Any refusal returns without calling `vkCreateDevice`:

- Two expectations: `ZINK_E16_EXPECT_UUID` (32 lowercase hex, nonzero) and `ZINK_E16_EXPECT_RDEV` (canonical `major:minor`, major 226, minor at least 128).
- The DRM fd passed to Zink is a character device with those numbers.
- The instance reports exactly one physical device, on both the count and fill calls, and it is the handle Zink selected.
- That device is a discrete NVIDIA proprietary-driver GPU, API 1.2 or later, with `A100` in its name, the expected device UUID, an advertised `VK_EXT_physical_device_drm` and `hasRender` with matching render numbers.
- No device-group structure in `pNext`, even of one device; over-long or cyclic chains are refused.

Adapter and EGL changes:

- One screen attempt per loaded driver image, spent even when it fails.
- No screen without a DRM fd; software-renderer variables refuse, even when set empty.
- `eglInitialize` accepts only an explicit, valid DRM `EGLDevice` handle, so a default display is refused. There is no Zink or software retry.
- Zink selects only a sole enumerated device; the first-match and CPU selection code is removed.
- Zink's device-extension query now fails on an error or a changed count instead of continuing.
- Related fixes: a failed instance handle is cleared, and a failed fd duplication destroys the screen.
- Queues, extensions and features requested from the device are unchanged.

[Inference] Because E14's successful arms enumerated two NVIDIA devices, this gate would refuse in a like allocation.

## Trust model and acceptance criteria for any later use

A future use would need all of the following. None is established by E16.

1. The two expectations come from a trusted handoff by the separate, unchanged external E13b gate to a fresh process. The handoff must reject values already present in the inherited environment. The library reads environment variables and cannot tell who set them; no launcher or live identity acquisition exists.
2. The intended private libraries and EGL vendor are proven to be the ones loaded, **before** initialization. E16 does not achieve this.
3. The loader, layers, ICD and process are trusted. They can substitute or misreport what the gate queries.
4. The trusted launch keeps `ZINK_DEBUG` absent, as under E13b. In particular, Zink's validation mode with its layer missing can reach teardown before dispatch is initialized. This path is excluded, not fixed, and was not runtime tested.

The one-attempt latch is local to one loaded library. It is not process-wide or global: another copy, another Vulkan caller, a layer or an ICD can create devices outside it. Instance creation and enumeration happen before the veto. E16 gives **no runtime assurance**.

## Methods

Source: [`mesa-24.2.8.tar.xz`](https://archive.mesa3d.org/mesa-24.2.8.tar.xz), SHA-256 `999d0a854f43864fc098266aaf25600ce7961318a1e2e358bff94a7f53580e30`, which `build.sh` enforces. The hash pins the downloaded archive; it was not compared with a published checksum. This is upstream source, not the Ascend `24.2.8-5.el9_6` build.

Two separate environments, neither of them Ascend:

**Compile check, Linux arm64 container.** From the repository root, with `MESA_TAR` the absolute tarball path and `OUT` an empty absolute directory:

```sh
docker build --platform linux/arm64 -t e16-zink-toolchain - < research/private-zink/Containerfile
```

The image command is the one documented in the `Containerfile`; it fetches Debian packages. The container command is the invocation used, with the two local paths written as variables:

```sh
docker run --rm --platform linux/arm64 --network none --cap-drop ALL --security-opt no-new-privileges --cpus 2 --user "$(id -u):$(id -g)" \
  -v "$PWD/research/private-zink:/work:ro" -w /work \
  -v "$MESA_TAR:/in/mesa.tar.xz:ro" -v "$OUT:/out" \
  e16-zink-toolchain sh build.sh /in/mesa.tar.xz /out
```

The same command amends an earlier `OUT`: the script first requires the source tree to equal a fresh patched extraction. It applies the patch with no fuzz, builds private EGL, Gallium (Zink only) and GL dispatch libraries, and inspects objects, symbols and library search paths without loading them.

**Gate tests, local Apple clang on arm64 macOS.** From `research/private-zink`:

```sh
T=$(mktemp -d)
tar -xf "$MESA_TAR" -C "$T" mesa-24.2.8/include/vulkan mesa-24.2.8/include/vk_video
FL="-std=c11 -Wall -Wextra -Werror -pedantic -I$T/mesa-24.2.8/include"
cc $FL -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all test_gate.c -o "$T/san" && "$T/san"
cc $FL -O2 -DNDEBUG test_gate.c -o "$T/opt" && "$T/opt"
otool -L "$T/san" "$T/opt"
nm -u "$T/san" "$T/opt" | grep -iE 'vk[A-Z]|vulkan|dlopen'
```

## Evidence

**Identity of what was checked (SHA-256):**

| Item | SHA-256 |
| --- | --- |
| `mesa.patch` | `1e7e715c6318db722ca22344cd6a7012eabad3b4d05d68c4acb0a4439ffd924f` |
| `e16_gate.h` | `acb57ff6ee2f0f76d9e11dafbb3810db92a82d73797a55d4272d585b7f9aa386` |
| `test_gate.c` | `d4d5684d1874b6fe6745e2160581d19638b5e1d4d03f68511249a0503f60426e` |
| `build.sh` | `86bb2a4eee5e14e5e4ab90dc67759403be63efc59ff83d868bc9469e1ce218e6` |
| `Containerfile` | `d38f882c147c46a39fd56c916ee28df9a2769db32061358efecc48dec05f1e73` |
| `toolchain.txt` | `a495403ce9c4dada2faf97ceac52f25e3e78e7da00bd785fb7869225b0d517d2` |
| Toolchain image ID | `93bf736d471358db9a5d80553506c13000880f0d2a7b134357482c70ecb9b470` |
| Built `libEGL_mesa.so.0` | `b0ecba992fbb32436c60e2a5fca65dfe8e3df61d863f8aca4aff731d81b37bbf` |
| Built `libgallium-24.2.8.so` | `ee6356c1eb2bfcf1e38995a7f819dd67495822e695ba82a46a410598d94f7b55` |
| Built `libglapi.so.0` | `4b732020ecd0cb43d89cf832c505133a79d5749fb3f7e23a404a8d62e3ec58f8` |

Built libraries are not committed; their hashes identify this build and are not a reproducibility claim for other images.

**Compile check (GCC 14.2.0, Meson 1.7.0, Ninja 1.12.1): pass.**

- A clean build and an incremental build both exited 0 with `proof: ok` and identical library hashes. The clean log had no `warning:` lines.
- The required EGL, loader, pipe-loader, kopper and Zink objects were built with libdrm and Zink support; `zink_screen.c` depends on `e16_gate.h`.
- Zink is the only Gallium driver. The only installed libraries are the three above, each with `DT_RPATH=$ORIGIN`. The driver is linked into `libgallium`; no `*_dri.so` is expected.
- The installed GLVND vendor file names the private `libEGL_mesa` by relative path.
- Surfaceless and software-winsys code is still compiled in. Its refusal depends on runtime logic that was not exercised.

**An intermediate failure.** A build of an earlier revision compiled, then its proof script exited 1: it looked for a `pipe_loader_drm.c` object belonging to a target outside the default build. `build.sh` now checks only compiled objects and fails if a required source has none. The passing results above are from the final script.

**CPU gate tests (Apple clang 21.0.0): pass**, with 0 failures under ASan+UBSan `-O1` and under `-O2 -DNDEBUG`.

- 180 uniquely labelled synthetic gate cases: 164 expect zero create calls and 16 expect exactly one (7 successes, 9 propagated errors). These call `e16_create` against fake functions; they are **not 180 Vulkan calls**. Some cases reuse the preceding fixture.
- Separately, 18 `e16_singleton` selection checks and one NULL-argument selection check.
- The count came from a temporary instrumented copy of the test; the tracked test was unchanged.
- The test binaries had no undefined Vulkan or `dlopen` symbols.
- Not covered: the patched Mesa adapter and EGL control flow, the latch, environment reading and `fstat`. No failing-first run was made. The tests do not compile `mesa.patch`; the container build does.

## Review

Review corrected earlier revisions before the final build: a shared sole-handle check at selection, failure on extension-query errors and changed counts, and a valid-device-handle requirement in `eglInitialize`. Reading the final patch also confirmed that a failed instance clears its invalid output, EGL retries are removed, a missing fd and software variables refuse, and a null screen and failed fd duplication are handled. This is reading, not execution.

## Limits

No driver, GPU or EGL path was executed. The build is linux/arm64 only: it says nothing about x86_64, Ascend, the `-5` downstream delta, rendering correctness, overlap or performance. The compute-only queue, extension and feature needed by the [E12](SPLIT-RESULTS.md) arrangement are not integrated.

The vendor file check is static. It does not show which libraries would resolve at runtime, and no live vendor setup is prescribed: under different libraries, [E14](INSTANCE-RESULTS.md) associated a Mesa-only EGL vendor selector with Vulkan instance failure.

## Next

Offline only: work out how the loaded library and vendor identity could be established before initialization, and test the adapter's control flow, including negative cases, against synthetic dispatch. This needs no GPU and grants no permission to use one.

## Native route: design note only

A documentation reading, not authorized or preregistered, refines [E15's native objective](SELECTION.md#native-objective-retained). For a future Vulkan CUDA-in-Graphics comparison:

- Arm A joins the rendering `VkDevice`; B is an ordinary non-primary context; C joins a second device on the same GPU. No documented CIG mode without a join was found, so A versus B changes mode and join together. A versus C tests the join target.
- Create both identically configured devices, each with its external queue, in all three arms; only the CUDA context arguments differ.
- One process per arm, raw [Driver API](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html), one explicit scheduling flag, no primary context, and checked current and stream contexts.
