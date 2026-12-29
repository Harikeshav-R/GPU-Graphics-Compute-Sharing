# Representative workload: RLinf LIBERO π0 PPO

Source review dated 2026-12-29. This is a **reference configuration**, not the user's confirmed deployment. No RLinf or LIBERO workload was installed or run. Process counts and ordering below are predictions from the code under the stated placement, not measurements. See [A01](ACCESS.md) for the login inventory and [A02](PREFLIGHT.md) for separate standalone GPU checks.

## Summary

- Representative config: [`libero_spatial_ppo_openpi`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/examples/embodiment/config/libero_spatial_ppo_openpi.yaml) at RLinf [`v0.4`](https://github.com/RLinf/RLinf/releases/tag/v0.4) = `2348ece3df113874671478be1360ae3115b346e3` (2026-10-20).
- With exactly one GPU visible and all roles colocated, expect 64 simulator subprocesses doing OpenGL rendering; policy CUDA work runs in separate rollout and actor processes. This is not a claim that the configuration fits.
- The synchronous config mostly alternates rendering and CUDA work. The [async PPO sibling](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/examples/embodiment/config/libero_spatial_async_ppo_openpi.yaml) is the upstream path where PPO training runs independently of rendering; as shipped it targets 8 GPUs.
- Pixels return to host memory on every render. There is no CUDA–GL interop on the traced path, so CUDA and GL have no API-level shared resource.

## Version and dependency record

Launch: `bash examples/embodiment/run_embodiment.sh libero_spatial_ppo_openpi` ([script](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/examples/embodiment/run_embodiment.sh)). Install path: [`requirements/install.sh`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/requirements/install.sh) `embodied --model openpi --env libero`.

| Item | What upstream specifies | Gap |
| --- | --- | --- |
| Python | 3.11.14 | — |
| LIBERO (**RLinf fork**) | `uv pip install rlinf-libero`, **unpinned** | PyPI latest is [0.1.3](https://pypi.org/project/rlinf-libero/0.1.3/) (2026-08-24). Its Python tree matched [`RLinf/LIBERO@abdd25c5`](https://github.com/RLinf/LIBERO/tree/abdd25c5e4bc6cb424c903c07d34abca05fe21ae) (branch `pypi`) under `libero/libero/`; the repo has no tags. |
| robosuite | via `rlinf-libero`: `>=1.4.0,<1.5.0` | A fresh resolve should pick [1.4.1](https://pypi.org/project/robosuite/1.4.1/) **[inference]**. |
| mujoco | via `rlinf-libero`: `>=3.0.0,<3.4.0` | Unpinned; highest in range at review was 3.3.7. |
| openpi | [`rlinf-openpi==0.1.1`](https://pypi.org/project/rlinf-openpi/0.1.1/), requiring `torch==2.7.1`, `jax[cuda12]==0.5.3`, `rlinf-transformer-openpi==4.53.2`, unpinned `lerobot` | **Conflict:** [`pyproject.toml`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/pyproject.toml) overrides `torch==2.11.0` for the preceding `uv sync`, then `uv pip install` adds rlinf-openpi. The installed torch/CUDA version is not established. |
| Ray, others | `ray[default]>=2.47.0`; `nvidia-nvcomp-cu12` unpinned | No `uv.lock` or other lockfile in the tag. |
| Model | local placeholder path; comment names [`RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT`](https://huggingface.co/RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT) | No HF revision; head at review `4ec11623fba96e1432e535e2c76a634a5e0bdb96`. |
| LIBERO assets | `RLinf/LIBERO-assets` (overridable by env var) | Downloader passes no revision. |
| Driver / GL / EGL | not specified; [Dockerfile](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/docker/Dockerfile) base is `nvidia/cuda:12.8.1`, Ubuntu 22.04 | Host driver is a free variable. |

For provenance, PyPI lists the following SHA-256 values for the `py3-none-any` wheels: [rlinf-libero 0.1.3](https://pypi.org/pypi/rlinf-libero/0.1.3/json) `6d66835128856cee77d3252dda902bf33c5478305670496ec5137abd05e770a5`, [robosuite 1.4.1](https://pypi.org/pypi/robosuite/1.4.1/json) `62587cd5888d9d3d813f3ffcc7017f6f77efa618952527a0b9bb139ffd0a3741`. These identify reference artifacts, not a lock. Record actual resolved packages, composed config, launch overrides, asset/model revisions and driver before reproduction.

## Effective configuration

The [training environment defaults](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/examples/embodiment/config/env/libero_spatial.yaml) set camera dimensions. The fork's [ControlEnv and OffScreenRenderEnv](https://github.com/RLinf/LIBERO/blob/abdd25c5e4bc6cb424c903c07d34abca05fe21ae/libero/libero/envs/env_wrapper.py#L22-L77) supply `agentview` and `robot0_eye_in_hand`, 20 Hz control and hard resets.

One node; `actor,env,rollout: all`; 64 train envs; `pipeline_stage_num: 1`; 8 rollout epochs of 240 env steps; 5-action chunks (48 chunks per epoch); two 256×256 cameras; `use_fixed_reset_state_ids: true`; `auto_reset: false`; train video on; offload off; eval off (`val_check_interval: -1`). Actor: FSDP, `no_shard`, global/micro batch 2048/128, 4 update epochs. Defaults not set in YAML: `overlap_env_bootstrap=false`, `use_training_pipeline=false`, `skip_intermediate_renders=false`, `collect_final_values=true`.

## Process topology (one GPU)

```text
Ray driver: train_embodied_agent.py (EmbodiedRunner)
├─ Actor Ray worker      CUDA: π0 + value head, optimizer (PPO)
├─ Rollout Ray worker    CUDA: second π0 copy (inference)
├─ Env Ray worker        orchestration; CPU tensors on this path
│   └─ 64 × multiprocessing "spawn" subprocesses
│       each: one OffScreenRenderEnv = CPU MuJoCo physics + its own EGL/GL context
└─ Ray channel / manager actors
```

With N GPUs there is one actor/rollout/env worker per GPU and `64/N/pipeline_stage_num` simulators per env worker and stage ([env worker](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/env/env_worker.py#L149); [`ReconfigureSubprocEnv`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/envs/sim/libero/venv.py#L236-L265)). The vector env sends all actions, then waits for all results.

## GPU and GL/EGL selection

1. The launch script defaults `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`. The env vars must also reach Ray workers if Ray was started separately (not traced).
2. When EGL rendering is detected, RLinf prepares each worker's `CUDA_VISIBLE_DEVICES`, translates the first CUDA device to an EGL index via `EGL_CUDA_DEVICE_NV`, and exports `MUJOCO_EGL_DEVICE_ID` / `EGL_DEVICE_ID` ([`nvidia_gpu.py`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/scheduler/hardware/accelerators/nvidia_gpu.py#L383-L456)). Lookup failure falls back to the CUDA id, which can select the wrong GPU. A UUID rather than a numeric id also takes the fallback. Check inherited values and the **actual** device in every simulator.
3. robosuite 1.4.1 (`renderers/context/egl_context.py` in the [wheel](https://pypi.org/project/robosuite/1.4.1/#files)) picks `eglQueryDevicesEXT()[MUJOCO_EGL_DEVICE_ID]`, creates a platform-device display and a desktop-GL context, and binds it without a surface.
4. **Possible startup failure [inference]:** robosuite 1.4.1 `utils/binding_utils.py` also asserts that the `MUJOCO_EGL_DEVICE_ID` string is contained in `CUDA_VISIBLE_DEVICES`. RLinf deliberately allows the two numbering schemes to differ; when the EGL index is not in that string, import should fail.
5. `MUJOCO_GL=osmesa` renders on the CPU and removes the GL side of the problem. A Mesa/software EGL device selected by a bad fallback index would do the same **[inference]**.

## Render and readback path

Per env step: CPU controller and several MuJoCo substeps (robosuite timestep 0.002 s, 20 Hz control) → one `mjv_updateScene` + `mjr_render` per camera, under a per-process lock → `mjr_readPixels` into a NumPy array (`binding_utils.py`, `MjSim.render`). MuJoCo documents this call as [framebuffer-to-CPU transfer](https://github.com/google-deepmind/mujoco/blob/main/doc/programming/rendering.rst).

Then: pickle over a `multiprocessing.Pipe` (`share_memory=False`) → env worker rotates 180° and `torch.stack`s ([`_wrap_obs`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/envs/sim/libero/libero_env.py)) → RLinf channel (transport internals not traced) → rollout moves observations to CUDA. Actions return through an explicit `.detach().cpu()` ([`_send_actions`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/rollout/hf/huggingface_worker.py#L809-L815)).

[`chunk_step`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/envs/sim/libero/libero_env.py#L929) renders all five substeps: 640 camera images (64 envs × 2 cameras × 5) per chunk, while the policy consumes the last substep's 128 (about 25 MB raw). Videos may consume the others.

**Reset churn:** training reconfigures every env on each reset, one env at a time (`env.close()`, new `OffScreenRenderEnv`), robosuite's default `hard_reset=True` then rebuilds the sim and its render context again on `reset()`, and RLinf runs 15 rendered settle steps ([`_reconfigure` / `reset`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/envs/sim/libero/libero_env.py#L793-L870)). GL contexts and their resources are short-lived; any mechanism that attaches to them must survive repeated creation and destruction.

## Where CUDA work comes from, and its dependencies

| CUDA work | Depends on | Can coincide with rendering? |
| --- | --- | --- |
| Rollout action inference | the just-rendered observation; the next render depends on its actions | Not for the same batch at `pipeline_stage_num: 1`. |
| Rollout terminal/value inference | the **previous** chunk's post-action observation | Yes **[inference]**, see below. |
| Actor advantage computation and PPO training | a completed rollout | Not by default in the sync runner. |
| Weight sync / cache clearing | actor update | Between rollouts. |

The traced path calls standard MuJoCo stepping, not a CUDA physics backend. The [env worker's terminal condition](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/env/env_worker.py#L890-L942) and [rollout send/publish order](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/rollout/hf/huggingface_worker.py#L850-L907) matter more for overlap than the number of simulator processes.

**Synchronous loop.** The [env worker](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/env/env_worker.py#L1090) blocks for actions, steps and renders, then sends the next observation. Rollout infers, sends actions, and only then completes the attached previous transition. When any env was done in that chunk (or it was the last chunk), [`_publish_env_part`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/rollout/hf/huggingface_worker.py#L723-L757) runs another full policy call for values, while the simulators can already be executing the new actions. At the last chunk it can similarly coincide with next-epoch reset rendering. How often the windows intersect on the GPU is unmeasured.

**Training phase.** The [runner](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/runners/embodied_runner.py#L544-L553) waits for rollout before training. Setting `runner.overlap_env_bootstrap=true` starts the next rollout's env reset/render during `run_training`; that covers only the bootstrap, not a whole rollout. `use_training_pipeline` is another, untraced, overlap path.

**Ways to get more independent work** (all change the baseline):

- **Async PPO** (`run_async.sh`, `train_async.py`): env and rollout [loop continuously](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/env/async_env_worker.py#L55-L80) while the actor trains; rendering does not wait for a training step (staleness threshold 2). Shipped values: GPUs `0-7`, 128 envs, 2 rollout epochs, train video off. A one-GPU override (`component_placement` = `0`, giving 128 simulators unless reduced) is untested; VRAM for both model copies, optimizer and EGL contexts is unknown.
- **`pipeline_stage_num: 2`**: inference for one env batch can coincide with rendering the other **[inference]**.

## Runtime paths that undermine same-GPU overlap

1. **Lockstep dependency:** the main inference and render phases of the sync config cannot overlap by construction.
2. **Idle simulators during training** in the default sync runner.
3. **Process and context boundaries:** 64 GL processes versus separate CUDA processes. Host-side concurrency does not show GPU-side concurrency; this record does not assess how the driver schedules those contexts.
4. **Small, bursty GL work [inference]:** 256×256 renders separated by CPU physics, synchronous readback, pipe serialization and an all-env barrier. Overlap may be rare even if the GPU permits it; GL GPU-time is unmeasured.
5. **Context churn** on reset (above).
6. **Silent wrong-device or CPU rendering:** EGL index fallback or OSMesa.
7. **Workaround that changes topology:** upstream `main` added `use_subproc_vector_env: false` after `v0.4` ([`f75a329e`](https://github.com/RLinf/RLinf/commit/f75a329e13c585dfe6669ee4bd4fef38480cf0df), 2026-12-29; default remains subprocesses). Its [FAQ](https://github.com/RLinf/RLinf/blob/f75a329e13c585dfe6669ee4bd4fef38480cf0df/docs/source-en/rst_source/resources/faq.rst) reports black EGL frames with multi-process rendering on some GPU/driver combinations. In-process mode puts simulators in one env-worker process and runs them sequentially, reducing GL processes but not merging them with the CUDA processes. `main` has diverged substantially (213 commits past `v0.4`), so it is not the baseline here.

## Unknowns and follow-up checks

- Resolved torch, CUDA runtime, robosuite and mujoco versions after a fresh install; whether the torch conflict installs cleanly.
- Whether the target node exposes NVIDIA EGL without root. The upstream [`sys_deps.sh`](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/requirements/sys_deps.sh) installs packages and EGL vendor JSON with `sudo`; `install.sh --no-root` skips it.
- At runtime: `GL_RENDERER` and GPU UUID for both CUDA and EGL; whether the robosuite assertion fires; whether 64 (or 128) contexts render correct, non-black frames.
- GPU-timeline evidence of how often terminal inference, training and renders actually intersect, and the GL/CUDA duty cycles.
- Whether JAX (a `rlinf-openpi` dependency) initializes a GPU backend and preallocates VRAM in these processes; not traced.
