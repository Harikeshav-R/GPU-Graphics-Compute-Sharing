# OSC: public-documentation review

Reviewed 2026-12-29 from public pages, mostly [osc.edu](https://www.osc.edu/). Unknowns below describe gaps in public documentation. See [login and scheduler observations](ACCESS.md) and [A02 compute-node evidence](PREFLIGHT.md): direct device EGL worked on one Ascend A100 with NVIDIA 580.95.05, without `vis`. This is not a site-wide support guarantee. Recheck living documentation and queue state before requesting resources.

Labels: **Documented** = stated by the linked source. **Inference** = our reading. **Unknown** = not established by the pages reviewed.

## Bottom line

- **Documented:** OSC lists Pitzer, Ascend and Cardinal, single-GPU jobs, hardware OpenGL through VirtualGL on GPU `vis` desktops, and Nsight with a DCGM opt-out ([GPU computing](https://www.osc.edu/resources/technical_support/supercomputers/gpu_computing), [VirtualGL](https://www.osc.edu/resources/available_software/software_list/virtualgl), [NVHPC](https://www.osc.edu/resources/available_software/software_list/nvhpc)). Only Ascend and Cardinal were checked via SSH.
- **Unknown:** whether a batch job can create a headless EGL context, whether CUDA-OpenGL interop works, what profiling counters a normal user may read, and whether any spatial-sharing mechanism (including MPS or MIG) is permitted or enabled. We found no OSC page on EGL, MuJoCo, MPS or MIG; a search miss does not prove absence.
- **Inference:** OSC is a plausible place for an EGL preflight and an unmodified baseline. Its hardware list says nothing about whether true CUDA/graphics co-execution is achievable there.

## Clusters and GPUs

| Cluster (SSH host) | GPU nodes | GPUs per node | Source |
| --- | --- | --- | --- |
| Pitzer (`pitzer.osc.edu`) | 32 | 2 x V100 16 GB | [Pitzer](https://www.osc.edu/resources/technical_support/supercomputers/pitzer) |
| | 42 | 2 x V100 32 GB | |
| | 4 | 4 x V100 32 GB, NVLink | |
| Ascend (`ascend.osc.edu`) | 24 | 4 x A100 80 GB, NVLink | [Ascend](https://www.osc.edu/resources/technical_support/supercomputers/ascend) |
| | 214 (190 in Slurm, 24 reserved for Kubernetes) | 2 x A100 40 GB, PCIe | |
| | 84 (third GPU available on 68) | 3 x A100 40 GB, PCIe | |
| Cardinal (`cardinal.osc.edu`) | 32 | 4 x H100 94 GB, NVLink | [Cardinal](https://www.osc.edu/resources/technical_support/supercomputers/cardinal) |

These are installed hardware, not free capacity or your project's entitlement. OSC pages disagree on H100 memory (94 GB on the Cardinal page, 96 GB on [GPU computing](https://www.osc.edu/resources/technical_support/supercomputers/gpu_computing)) and count (128 by 32 x 4; 132 on the [programming environment](https://www.osc.edu/resources/technical_support/supercomputers/cardinal/cardinal_programming_environment) page).

## Allocation and limits

**Documented:**

- Request GPUs with `--gpus-per-node=N`; partial GPU nodes can be requested. Specify `--account` ([GPU computing](https://www.osc.edu/resources/technical_support/supercomputers/gpu_computing)). The partition is normally chosen automatically.
- Default compute mode is `shared` (several CUDA processes per GPU allowed); `--gpu_cmode=exclusive` is optional ([GPU computing](https://www.osc.edu/resources/technical_support/supercomputers/gpu_computing)). The [CUDA page](https://www.osc.edu/resources/available_software/software_list/cuda) still says devices are configured exclusive: treat as a conflict and query the node. Process sharing is not evidence of spatial sharing.
- Interactive work: `salloc` (or `sinteractive`, whose environment can differ); request at most one hour to be eligible for debug nodes ([job submission](https://www.osc.edu/supercomputing/batch-processing-at-osc/job-submission)).

| Cluster | GPU partitions (max walltime) | Debug (1 h, max 2 nodes) | Other limits |
| --- | --- | --- | --- |
| [Pitzer](https://www.osc.edu/resources/technical_support/supercomputers/pitzer/batch_limit_rules) | `gpu` (16 GB), `gpu-exp` (32 GB), `gpu-quad` (7 d) | `gpudebug`, `gpudebug-exp` | 140 running GPU jobs, 4 GPU debug jobs per user |
| [Ascend](https://www.osc.edu/resources/technical_support/supercomputers/ascend/batch_limit_rules) | `nextgen`, `quad` (7 d) | `debug-nextgen`, `debug-quad` | 96 GPUs in use per user; add `--partition=quad` for 80 GB with 1-2 GPUs |
| [Cardinal](https://www.osc.edu/resources/technical_support/supercomputers/cardinal/batch_limit_rules) | `gpu` (7 d, max 12 nodes) | `debug` | 4 GPU debug jobs per user; no PBS compatibility |

## Access, login and use policy

**Documented:**

- SSH to a cluster login host (table above), verifying the published fingerprint, or use [OnDemand](https://ondemand.osc.edu). Use `sftp.osc.edu` for large transfers ([connecting](https://www.osc.edu/resources/getting_started/getting_connected)).
- Duo MFA is opt-in unless a project requires it ([MFA](https://www.osc.edu/supercomputing/portals/client_portal/multi_factor_authentication)). Repeated failed logins can temporarily block an IP, including a shared NAT address ([FAQ](https://www.osc.edu/resources/getting_started/supercomputing_faq)).
- Login nodes are for editing, building and job management; processes are limited to 20 minutes of CPU time ([login environment](https://www.osc.edu/supercomputing/login-environment-at-osc)). Computation goes through the [batch system](https://www.osc.edu/supercomputing/batch-processing-at-osc/batch-system-concepts).
- Do not SSH to compute nodes to start VNC sessions; OSC may treat repeats as abuse ([TurboVNC](https://www.osc.edu/resources/available_software/software_list/turbovnc)).
- [Code of ethics](https://www.osc.edu/supercomputing/support/codeofethics): use the account only for its authorized project; do not intentionally use programs that infiltrate systems or damage or alter their software components; do not use unauthorized mechanisms to avoid charges.

**Inference:** VUDA-style interception or page-table grafting through undocumented driver controls on shared nodes may fall under the integrity rule. Get written OSC approval before trying it; "no root needed" is not permission.

**Dates:** help desk closed through 2027-01-01 (reopens 01-04); all clusters down 2027-01-07, 07:00-21:00, and again 2027-05-05 ([system status](https://www.osc.edu/resources/system-status)).

## Software and driver state

**Documented:**

- RHEL 9; Ascend and Cardinal require explicit module versions ([Ascend](https://www.osc.edu/resources/technical_support/supercomputers/ascend), [Cardinal software](https://www.osc.edu/resources/technical_support/supercomputers/cardinal/cardinal_software_environment)).
- The [2026-11-05 rolling reboot](https://www.osc.edu/resources/technical_support/known_issues/rolling_reboots_across_all_osc_clusters_beginning_11052026) lists RHEL 9.6, Slurm 26.05.5 and Apptainer 1.5.4.
- CUDA 11.8.0, 12.4.1 and 12.6.2 modules are on all three clusters; other versions vary ([CUDA](https://www.osc.edu/resources/available_software/software_list/cuda)). VirtualGL and TurboVNC 3.1.1 are on all three.
- After the May 2026 upgrade, OSC described Ascend and Cardinal as using the proprietary NVIDIA driver, with a switch to the open driver under testing ([issue](https://www.osc.edu/resources/technical_support/known_issues/cumemhostregister_fails_with_cudaerrorinvalidvalue_on_rhel)).

**Unknown:** current driver version and flavor on each cluster. This matters for anything relying on undocumented driver behavior; record it per node.

## Graphics paths

### VirtualGL and vis desktops (OSC-documented)

- GPU nodes do not start an X server by default "because it impacts computational performance"; add `--gres=vis` to use the GPU for visualization ([FAQ](https://www.osc.edu/resources/getting_started/supercomputing_faq)).
- The documented use is `vglrun <app>` inside an OnDemand VDI or Interactive HPC `vis` desktop ([VirtualGL](https://www.osc.edu/resources/available_software/software_list/virtualgl)); its example check is `vglrun glxinfo | grep OpenGL`. A batch alternative starts TurboVNC in a `--gres=vis` job and tunnels through a login node ([VNC HOWTO](https://www.osc.edu/resources/getting_started/howto/howto_use_vnc_in_a_batch_job)).
- VDI apps are limited to 24 h and are not for intensive work; use Interactive HPC desktops for that ([OnDemand](https://www.osc.edu/resources/online_portals/ondemand)).
- Caveats: a Cardinal [VirtualGL breakage](https://www.osc.edu/resources/technical_support/known_issues/gpuvis_nodes_for_various_ood_apps_are_broken) is marked resolved; some applications need [explicit preload paths](https://www.osc.edu/resources/technical_support/known_issues/starccm_does_not_use_vis_node_gpu); [ParaView](https://www.osc.edu/resources/available_software/software_list/paraview) notes OnDemand use does not work on all clusters.

**Inference:** an X server is an extra GPU client and a changed performance condition. Keep `vis` off for the headless baseline, and never compare results across `vis` and non-`vis` runs as if equivalent.

### Headless EGL (not OSC-documented)

- **Unknown:** presence of NVIDIA EGL libraries and vendor files on compute nodes, and access to GPU device files (`/dev/nvidia*`, `/dev/dri/*`) from a Slurm job.
- **Documented (upstream):** VirtualGL 3.1.1 also has an EGL back end selected with `VGL_DISPLAY=eglN` or a `/dev/dri/cardN` path. It needs no 3D X server but does need device access granted by the administrator; its sanity check is `eglinfo egl0` ([server configuration](https://github.com/VirtualGL/virtualgl/blob/3.1.1/doc/unixconfig.txt)). OSC does not document that it configured this.
- **Inference:** an application that creates its own EGL context does not need VirtualGL; VirtualGL mainly redirects X11/GLX applications.
- **Documented (upstream):** [EGL_NV_device_cuda](https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt) maps an EGL device to a CUDA device. Use it to prove that rendering and CUDA use the same allocated GPU; do not assume `egl0` is that GPU.

## `vis` and `nsight` GRES, and charging

**Documented:**

- `--gres=vis`: visualization on the allocated GPUs (X server) ([FAQ](https://www.osc.edu/resources/getting_started/supercomputing_faq), [job options](https://www.osc.edu/book/export/html/2860)).
- `--gres=nsight`: DCGM is disabled on the job's nodes so Nsight can use performance counters ([issue and fix](https://www.osc.edu/resources/technical_support/known_issues/nsight_gpu_profiler_not_working_due_to_dcgm_conflict), [NVHPC](https://www.osc.edu/resources/available_software/software_list/nvhpc)).
- **(upstream)** A Slurm GRES marked `no_consume` has no finite count that requests use up ([`slurm.conf`](https://slurm.schedmd.com/slurm.conf.html)). `--gres` takes one comma-separated list ([`sbatch`](https://slurm.schedmd.com/sbatch.html)).
- GPU-node jobs are charged core-hours plus GPU-hours at different rates; memory above the per-core default raises the effective core count, and multi-node jobs are charged for whole nodes ([charging](https://www.osc.edu/node/5526)). Rates depend on project type; the price sheet is requested through [OSC Sales](https://www.osc.edu/content/academic_fee_model_faq).

**Inference:** `no_consume` grants neither an exclusive GPU nor an exclusive node. `--gres=vis,nsight` is a candidate syntax, not a verified OSC combination. Confirm site support before combining them.

**Unknown:** any surcharge for `vis` or `nsight` (none is listed); their startup or runtime overhead beyond the X-server statement; what `nsight` does to other jobs on a shared node; whether job dashboards lose GPU metrics when DCGM is off.

## Profiling and monitoring

- **Documented:** `nsys` and `ncu` come with `nvhpc` modules (example `nvhpc/25.1`) and need `--gres=nsight`; [`cuda-gdb`](https://www.osc.edu/resources/available_software/software_list/cuda) comes with CUDA modules. [`gpu-seff`](https://www.osc.edu/resources/getting_started/osc_custom_commands/gpu_seff) reports job GPU utilization and memory; job dashboards show GPU metrics ([example](https://www.osc.edu/resources/technical_support/known_issues/gpu_memory_not_released_causing_oom_in_subsequent_jobs)).
- **Unknown:** whether disabling DCGM is sufficient for hardware counters or context-switch tracing as a normal user. NVIDIA can restrict counters to administrators ([ERR_NVGPUCTRPERM](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters), upstream).
- **Inference:** utilization percentages and dashboards cannot prove overlap of CUDA and graphics work.

## Minimal nonprivileged preflight

[A02](PREFLIGHT.md) completed steps 1–2 on Ascend, running the CUDA check first to identify the GPU. Step 3 was unnecessary. [A03](PROFILING.md) attempted step 4 with separate approval: kernel activity visible, GL API calls but no GL GPU workloads, counter probes unsuccessful. System-scope switch collection was not attempted.

[A04](TIMING.md) confirmed GL timestamps on the same class of A100. Longer batches produced Nsight GPU workload rows without swaps, but no ranges isolated from readback. Counter and switch questions remain open.

1. Recheck [A01](ACCESS.md) queue state and obtain approval for the project and cost. Request one node, one task, four CPU cores, **one GPU**, at most ten minutes on Ascend `debug-nextgen` (alternative: Cardinal `debug`). Validate the request and local limits first. No `vis` or `nsight` for the initial direct-EGL smoke test.
2. In the job, compare scheduler assignment and visible device mapping with driver version, UUID, compute mode and MIG state. Check vendor EGL libraries and access to the allocated device. Create a real offscreen GL context, draw and read back, then run a known-answer CUDA kernel per the [study protocol](EXPERIMENT.md). Never probe an arbitrary `egl0`. Record missing libraries, initialization errors and software fallbacks separately.
3. If EGL fails, an Interactive HPC `vis` desktop with `vglrun glxinfo | grep OpenGL` tests a **different path**. Success there does not validate headless EGL. Ask OSC Help before concluding hardware graphics is unavailable.
4. For measurement, separately authorize a short GPU job with `--gres=nsight` and a versioned NVHPC module. Test actual trace and counter collection on the two isolated workloads. Never disable monitoring manually or change driver permissions.

## Open questions for OSC Help

1. Is headless EGL on GPU compute nodes supported without `--gres=vis`, per cluster?
2. Can GPU context-switch capture be isolated and authorized for a shared-node allocation? How should a user diagnose `Already under profiling` with `--gres=nsight` without changing node monitoring?
3. What are each cluster's driver version and flavor, and is the open-driver switch done?
4. Are MPS or MIG available or allowed?
5. Is research using interception or undocumented driver interfaces allowed, and under what isolation (for example a whole node)?
6. Do `vis` or `nsight` change charges or node sharing?
