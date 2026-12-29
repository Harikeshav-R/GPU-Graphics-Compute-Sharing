# OSC login and scheduler inventory — A01

**2026-12-29 · Observed, login nodes only.** Question: can the supplied account reach a plausible GPU queue without privileged changes? Yes for login and scheduler discovery; **no compute node allocated or inspected**. See [OSC policy and request options](OSC.md) for what is allowed. Not a CUDA, graphics or performance experiment.

## Evidence

| Check | Ascend | Cardinal |
| --- | --- | --- |
| Noninteractive SSH, own Slurm association | Login succeeded; association visible | Login succeeded; association visible |
| GPU resources advertised by Slurm | A100, 2/3/4 per node; `debug-nextgen` and `debug-quad` **up**, 1 h limit; generic `debug` **inactive** | H100, 4 per GPU node; `debug` **up**, 1 h limit, also contains CPU nodes |
| GPU-node resource labels | `vis:no_consume:1`, `nsight:no_consume:1` | Same |
| Module listings (selection, not loaded) | CUDA 11.8.0, 12.4.1, 12.6.2, 12.8.1, 12.9.1, 13.2.1 | Same plus 12.1.1, 12.2.2, 12.3.2 |
| Other advertised modules | NVHPC 24.11 / 25.1, VirtualGL 3.1.1 | Same |

Neither query of the user's running jobs returned a row containing `gpu` in `%b`. This field alone need not capture every allocation. No project was selected or charged by this investigation. No account identifiers, raw scheduler dumps or unrelated workload data retained here.

The default isolated login Python did not resolve distribution metadata for `rlinf`, `libero`, `robosuite` or `mujoco` on either site. No matching version lines in Ascend's filtered module listing either. These are **not** checks of user environments, source checkouts, containers or compute images. [Workload versions](WORKLOAD.md) are reference inputs, not an observed installation.

## Method and limits

Base `bc485e2` (clean at start); local research notes only, no project software involved. macOS arm64 client, system SSH, default login environments. Initial Ascend strict host-key check stopped before login (no known ED25519 key). Compared each server's ED25519 SHA-256 fingerprint to OSC's [Ascend](https://www.osc.edu/resources/technical_support/supercomputers/ascend/ssh_key_fingerprints) and [Cardinal](https://www.osc.edu/resources/technical_support/supercomputers/cardinal/cardinal_ssh_key_fingerprints) publications; both matched. Used temporary pinned host files, strict checking, batch mode, no forwarding or permanent host-key changes. Client warned about non-post-quantum key exchange. No credentials recorded.

Read-only queries, grouped for repetition on the corresponding login nodes (check host identity first):

```sh
sinfo -h -o '%P %G' | sort -u
sinfo -h -p debug -o '%P %a %l' | sort -u
# Ascend only:
sinfo -h -p debug-nextgen,debug-quad,nextgen,quad -o '%P %a %l %c' | sort -u
sacctmgr -nP show associations where user="$USER" format=Cluster,Account | awk -F'|' '$1~/^(ascend|cardinal)$/ && $2!="" {a[$1]=1} END{for(c in a) print c, "has user association"}'
squeue -h -u "$USER" -t RUNNING -o '%b' | awk '/gpu/{n++} END {print n+0}'
module -t avail cuda nsight 2>&1 | grep -Ei 'cuda/|nsight'
module -t avail nvhpc virtualgl 2>&1 | grep -Ei '^nvhpc/|^virtualgl/'
# Ascend only:
module -t avail rlinf libero robosuite mujoco 2>&1 | grep -Ei 'rlinf/|libero/|robosuite/|mujoco/'
for pkg in rlinf libero robosuite mujoco; do
  python3 -I -c 'import sys,importlib.metadata as m;print(sys.argv[1],m.version(sys.argv[1]))' "$pkg"
done
```

The metadata probe originally suppressed Python diagnostics and reported unsuccessful queries as unresolved; cause unknown. No random inputs. This snapshot is not a reservation, authorization to use a particular project, evidence of an idle GPU, or proof that resource options can be combined. A toolkit listing says nothing conclusive about the active kernel driver. Confirm project scope and budget before a charged job.

**Subsequent evidence:** [A02](PREFLIGHT.md) rechecked Ascend `debug-nextgen` and established driver, device mode, CUDA identity and EGL rendering in one authorized allocation. Measurement access for the [proposed study](EXPERIMENT.md) remains unverified.
