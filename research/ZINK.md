# E13a — translated-OpenGL feasibility, gate 1: render node and Mesa/Zink discovery

**Status: preregistration. No job has run and no result exists.** Written 2026-12-30, before any E13 collection on the target. Base revision `f494aabf83746576481a5ac05215fd29b9edb5e3`; local changes: this record and `research/zink/`. Implements gate 1 of [the E13 plan](PLAN.md#next-direction-after-e12); background in [VUDA and Zink](VUDA.md#keeping-gl-calls-zink). Decision rules do not change after collection; any earlier change is listed under [amendments](#amendments).

## Question

In one Ascend allocation, with nothing installed or overridden: (a) does a DRM render node for the CUDA-visible GPU exist and open for this user, and (b) do the default system paths hold the Mesa EGL, Zink and loader libraries?

No outcome shows that Zink initializes, that hardware translated GL renders, or anything about sharing or overlap. Gates 2 and 3 are not attempted.

**Scope: the DRM-backed EGL platforms (surfaceless and device) that the [E13 plan](PLAN.md#next-direction-after-e12) names.** A non-pass says nothing about any other route to translated or native GL (for example an X server or VirtualGL path); those are untested, and this result must not be reread as covering them.

## Design

One job, one non-MIG GPU, five-minute debug allocation, discovery bounded to about two minutes, one attempt. No build, calibration or randomness. A single `/usr/bin/python3` process ([`zink/run.py`](zink/run.py), standard library only) collects both inventories independently; either is collected even if the other fails.

**Allocation trust boundary.** The job is submitted with `job.sh submit`, which refuses a shell carrying `CUDA_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL` or `SLURM_JOB*`, `SLURM_STEP*`, `SLURM_GPUS*` variables, a non-empty `LD_PRELOAD` or `LD_AUDIT`, or a `BASH_ENV` other than the site's `/apps/lmod/lmod/init/bash` (which must not be writable by the submitter). That file is part of the standard module environment: it is owned by a site account and group-writable, not root-owned or RPM-owned (read-only login check, 2026-12-30), so it is trusted as site software, not verified. The guard only refuses to pass such an environment to the job; it cannot undo what already ran in the submitting shell. It writes a `submitted` marker atomically before `sbatch`, so a second attempt is refused while the job is queued or after a failed `sbatch`. The job requires a single `SLURM_JOB_GPUS` entry and uses the Slurm-set `CUDA_VISIBLE_DEVICES` unchanged; exactly one CUDA device must result, corroborated by UUID and PCI address. Slurm's global IDs are [not the cgroup-relative CUDA ordinals](https://slurm.schedmd.com/gres.html#GPU_Management), so the two are never compared or used to select a device. That the visible GPU is the allocated one rests on trusting Slurm's mask and the site's device confinement (`ConstrainDevices=yes` with `task/cgroup` in the controller configuration, read with `scontrol show config` on an Ascend login node on 2026-12-30, Slurm 26.05.6; `job.log` also records the node's line if readable). This is configuration, not an independent proof of allocation or isolation.

**Permitted actions.** CUDA driver identity calls (no context); `nvidia-smi -i <that UUID>`; reads of that GPU's sysfs entries, plus `/sys/class/drm` links when it has no render entry; `lstat`, one `O_RDWR|O_CLOEXEC|O_NOFOLLOW` open, `fstat` and close of that GPU's render node only; `stat` and manifest reads under system paths; `rpm -qf` and `ldd` on trusted system libraries, run with only `PATH=/usr/bin:/bin` and `LC_ALL=C`; `module -t spider` to list names (Lmod may update its own per-user cache). **Not permitted:** DRM ioctls, device writes, opening any other GPU's node, loading modules or driver libraries other than `libcuda`, EGL/GL/Vulkan initialization, environment overrides, installation.

### Evidence recorded

`out/result.json` holds every finding, not only verdicts ([`device.py`](zink/device.py), [`libraries.py`](zink/libraries.py)):

- **Device:** allocation token kinds; CUDA device count and visibility match; `nvidia-smi` UUID and PCI match, MIG mode, model, driver; PCI sysfs directory and vendor; render-entry count, `lstat`/open/`fstat` outcomes; `identity_verified`, true only after all identity checks.
- **Libraries:** Mesa EGL vendor manifest, `libEGL_mesa`, `zink_dri.so`, EGL, GL and Vulkan loaders with symlink chain, trust, package and `ldd` dependencies; Vulkan ICD manifests (informational); names of set override variables and of libraries shadowed by `LD_LIBRARY_PATH`. The inventory describes the **default** system vendor and driver directories only. It is `inconclusive`, never `pass` or `missing`, if `LD_PRELOAD`, `LD_AUDIT`, `LIBGL_DRIVERS_PATH`, `LIBGL_ALWAYS_SOFTWARE`, `GBM_BACKENDS_PATH`, `MESA_LOADER_DRIVER_OVERRIDE`, `GALLIUM_DRIVER`, `__EGL_VENDOR_LIBRARY_DIRS`, `__EGL_VENDOR_LIBRARY_FILENAMES`, `VK_ICD_FILENAMES` or `VK_DRIVER_FILES` is set (even empty), or if `LD_LIBRARY_PATH` holds a same-named copy of an inventoried library or dependency, because the active environment then differs from what was inventoried.
- **Modules:** listing status and the Mesa/Zink and VirtualGL/GLVND module names.

`job.log` adds the base revision, staged hashes, OS, kernel, Python, `rpm -q` package versions, the `ConstrainDevices` line if readable, which loader-relevant variables are set (no values) and `CUDA_DEVICE_ORDER` as `unset`, `pci-bus-id`, `fastest-first` or `other`.

No UUID, PCI address, device minor, private path or job identifier is recorded. An inventory that raises, is malformed or matches an identifier pattern is replaced by an inconclusive stub naming only the reason; its observations are then lost.

### Controls

There is no in-job positive control for an accessible render node. The device result rests on the CUDA → `nvidia-smi` → sysfs → `/dev` agreement above; the absence, denial, ambiguity and mismatch paths of both inventories and of the decision are checked before collection by `zink/test_*.py` on injected fixtures, which do not exercise the target.

## Decision

Applied by `run.py`, in order:

| Condition | `decision` |
| --- | --- |
| GPU identity not verified | `inconclusive` |
| device `pass` and libraries `pass` | `pass` |
| device `denied` | `denied` |
| device or libraries `missing` | `missing` |
| otherwise | `inconclusive` |

Libraries `missing` counts as `inconclusive` for the decision if the module listing is unavailable or names a Mesa or Zink module: the default environment then does not show absence. The raw inventory status is kept. No result file, a nonzero exit or a failed pre-check is also `inconclusive`.

- `pass`: only this enables preregistering a separate E13b (gate 2). It does not authorize running it or installing Mesa.
- `missing`: a required item was reliably absent from what this process can see. `denied`: it exists but this user may not use it.
- `inconclusive`: nothing is concluded about absence.
- Every decision other than `pass` is a failed gate: under the plan's first-failure rule it ends E13 and is recorded. No retry; a later study would be a new, separately recorded decision.

## Limits

- One node, driver, job and default environment. Nodes and software stacks can differ.
- "Missing" covers `/usr/lib64`, the listed manifest directories and this process's `/sys` and `/dev` view. Module trees and private installs are not searched; module names alone are listed.
- Presence and link-time dependencies do not show that a library works, is new enough for the [Zink requirements](https://docs.mesa3d.org/drivers/zink.html), or finds its `dlopen`ed dependencies.
- Opening a render node does not show that EGL can create a context on it.

## Reproduction

```sh
# workstation
cd research/zink && python3 -B -m unittest test_run test_device test_libraries
bash job.sh stage NEWDIR f494aabf83746576481a5ac05215fd29b9edb5e3   # transfer NEWDIR privately
# login node, in NEWDIR/zink, from a clean login shell (no CUDA_VISIBLE_DEVICES,
# GPU_DEVICE_ORDINAL, SLURM job variables, LD_PRELOAD or LD_AUDIT; `submit` refuses them)
ACCOUNT="$ACCOUNT" bash job.sh submit   # debug-nextgen, 1 node, 1 task, 4 CPUs, 1 GPU, 5 min
# workstation, on the fetched evidence; EXTRA_RE lists private account, user and host strings
bash job.sh sanitize "$EXTRA_RE" job.log out
```

The operator verifies the staged hashes, including this record's, before submission and after collection.

## Amendments

None.
