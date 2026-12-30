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

## A05 — GPU inventory and single-A100 allocation feasibility

**2026-12-30, 18:08–18:09 UTC · Observed: scheduler metadata only, login nodes only.** Question: does Pitzer, Ascend or Cardinal have a node that meets [E20](E20.md)'s single-A100 requirement? Expected evidence: a Slurm node configured with exactly one A100. **Observed: no Slurm-configured GPU node has exactly one GPU.** E20 stays decision C. No job submitted, compute node entered, driver or GPU queried, or module or environment changed. Access rules: [current authorization](STATUS.md), [OSC policy](OSC.md).

Base `fbf17a4` plus the uncommitted access clarification in STATUS and E20. macOS client, system SSH; Slurm 26.05.6 on all three clusters; no random inputs. Login and scheduler queries succeeded on all three. Ascend and Cardinal host keys matched OSC's published ED25519 fingerprints (A01 links); Pitzer used an existing known-host entry. Only aggregates are retained, no raw output.

### Configured GPUs (Slurm GRES, not attested hardware)

| Cluster, model | GPUs/node | Nodes | GPUs configured |
| --- | ---: | ---: | ---: |
| Ascend, A100 | 2 / 3 / 4 | 205 / 67 / 24 (296) | 410 / 201 / 96 (707) |
| Pitzer, V100 only | 2 / 4 | 73 / 4 | 146 / 16 |
| Cardinal, H100 only | 4 | 31 | 124 |

These counts come from the live configuration, independently of published inventory. OSC's [Ascend page](https://www.osc.edu/resources/technical_support/supercomputers/ascend) gives 190 dual-GPU and 84 triple-capable nodes, against 205 and 67 configured here; the difference is unexplained.

An independent replay recomputed the Ascend totals of 296 nodes and 707 GPUs from sanitized grouped state counts (692 allocated, 15 not) and found the Pitzer and Cardinal state counts consistent. It did not recheck raw Slurm output or partition classification.

### Transient state (one instant)

Of the 15 Ascend A100 devices without a GPU allocation, 6 were on usable general-partition nodes, 2 on condo-only nodes and 7 on maintenance/reserved (unusable) nodes. One four-GPU node was draining, fully allocated. This is configured minus allocated `gres/gpu`; it ignores CPU, memory and planned holds (the free two- and three-GPU devices on general partitions were on planned nodes), so it is **not schedulable capacity**.

### Request validation (`sbatch --test-only`, Ascend)

One node, one task, ten minutes:

| Request | Result |
| --- | --- |
| Debug partitions, one GPU (also with `--exclusive` on `debug-nextgen`) | Accepted |
| Debug partitions: two GPUs on `debug-nextgen`; exclusive node with two or four GPUs | Rejected, `QOSMaxGRESPerNode` |
| `nextgen`: two GPUs; one or three with `--exclusive` | Accepted |
| `quad`: four GPUs with `--exclusive` | Accepted |

Per-node QOS GPU limits observed: debug 1, `nextgen` 3, `quad` 4. Acceptance is validation only: not a submission, reservation, budget check or evidence of isolation. Whether `--exclusive` with fewer GPUs than installed grants the rest was not determined.

### Interpretation and limits

- Every Slurm-configured A100 node has at least two GPUs, so a one-GPU allocation there is a subset of a multi-GPU node. [E20 gate 0](E20.md) requires exactly one NVIDIA display device in sysfs. The configured `ConstrainDevices=yes` (with `task/cgroup`, `select/cons_tres`) restricts [device access](https://slurm.schedmd.com/cgroup.conf.html), not sysfs inventory [INFERENCE]; [E14](INSTANCE-RESULTS.md) enumerated two NVIDIA devices in a one-GPU allocation. [`--exclusive`](https://slurm.schedmd.com/sbatch.html) excludes other jobs but does not remove devices. OSC documents [partial GPU-node requests](https://www.osc.edu/resources/technical_support/supercomputers/ascend/batch_limit_rules).
- Public OSC pages reviewed show no single-A100 node type or passthrough VM offering; absence there does not prove none exists.
- GRES metadata cannot reveal hidden devices or MIG state. Offerings outside the three clusters' Slurm configuration were not inventoried.
- Falsifier: an accessible OSC A100 host or full-passthrough VM with one A100 and attestation for the remaining E20 gate items.

**Next action:** do not submit E20 on OSC or relax the singleton gate. An existing single-A100 host is still needed ([E20 next input](E20.md)).

### Sanitized query templates

Client, with a verified host-key file:

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no \
  -o GlobalKnownHostsFile=/dev/null -o UserKnownHostsFile=<pinned> <user>@<cluster>.osc.edu 'bash -ls'
```

On each login node (`--test-only` on Ascend):

```sh
scontrol show node -o | awk '{g="";a=0;s="";p=""
 for(i=1;i<=NF;i++){k=$i;sub(/=.*/,"",k);v=substr($i,length(k)+2)
  if(k=="Gres")g=v; else if(k=="State")s=v; else if(k=="Partitions")p=v; else if(k=="AllocTRES")al=v}
 if(g !~ /gpu/) next
 m=split(al,t,",");for(j=1;j<=m;j++) if(t[j] ~ /^gres\/gpu=/){a=t[j];sub(/.*=/,"",a)}
 al=""; print g"|alloc="a"|"s"|"p}' | sort | uniq -c
scontrol show partition -o
scontrol show config | grep -E '^(TaskPlugin|SelectType|ConstrainDevices)\b'
sacctmgr -nP show qos <partition-qos> format=Name,MaxTRESPerNode
sbatch --test-only -A <account> -p <partition> -N1 -n1 --gpus-per-node=<g> -t 10 [--exclusive] --wrap=true
```
