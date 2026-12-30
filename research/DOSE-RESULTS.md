# E10 outcomes — fixed-work shared-memory reservation

Recorded 2026-12-30. Protocol: [DOSE.md](DOSE.md), frozen at submission and unchanged since (SHA-256 `91ba49ce…`, equal to `DOSE.submitted.md`). Base revision `8c9ec7d` with `research/dose/` and `DOSE.md` untracked at submission. One attempt each for jobs A (submitted 04:27:26Z) and B (04:28:23Z) on OSC Ascend, one A100-PCIE-40GB and driver 580.95.05 as reported by both; both completed in 28 s, exit 0, no retries.

## Verdict

**A, B and combined: Inconclusive.** The preregistered order-effect gate (treatment-first versus control-first median ratio differing by at most 0.10) failed once in each job:

| Job, restart, arm | Treatment-first | Control-first | Difference |
| --- | ---: | ---: | ---: |
| A, 1, `dual_gp` | 0.848 | 0.953 | 0.105 |
| B, 3, `dual_pg` | 0.805 | 0.961 | 0.156 |

Separately from that gate, B restarts 0 and 3 have primary ratios above 0.90, so B would not have been Material without it. No dual-specific verdict is given. Global gates, placebo and skew gates passed.

## Primary values

The restart statistic is the worse dual arm's median within-pair `ready_ns` ratio, 49152 / 0. The last two columns are descriptive: **slower dual / faster serial** = max(median `ready_ns` of `dual_gp`, `dual_pg`) / min(median of `gp`, `pg`), over the 8 measured rows of the 49152 contrast at one dose, so numerator and denominator are at the same dose. They were recomputed from the raw restart CSVs.

| Job, restart | Statistic | Slower dual / faster serial, dose 0 | dose 49152 |
| --- | ---: | ---: | ---: |
| A0 | 0.862 | 1.170 | 0.974 |
| A1 | 0.887 | 1.153 | 0.984 |
| A2 | 0.861 | 1.158 | 0.979 |
| A3 | 0.883 | 1.143 | 0.979 |
| B0 | 0.920 | 1.141 | 0.988 |
| B1 | 0.876 | 1.101 | 1.006 |
| B2 | 0.851 | 1.174 | 0.980 |
| B3 | 0.918 | 1.075 | 0.968 |

Other definitions give other numbers and are not interchangeable. Dosed slower dual over the *dose-0* faster serial is 0.946–1.006; dosed slower dual over the *slower* dosed serial is 0.944–0.976; slower dual over the sum of `gfx` and `ptx` solo medians is 1.11–1.19 at dose 0 and 0.97–0.99 at 49152.

## Controls and exploratory values

- Ready ratios at 49152 / 0, range over all eight restarts: graphics placebo 0.995–1.006; solo PTX 0.997–1.001; `gp` 0.986–1.046; `pg` 0.959–1.008. Both dual arms 0.828–0.920.
- Dual-arm ratios per restart were 0.90–0.96 (A) and 0.91–1.10 (B) at 24576, and 0.84–0.89 (A) and 0.84–0.96 (B) at 40960. No dose is selected and no monotonic relation is claimed.
- Probe: **supported** in both jobs. Median of per-SM maximum interval depth was 8, 6, 4 and 3 at 0, 24576, 40960 and 49152 bytes, on 108 SMs in every cycle. Median lane-0 recurrence interval per block fell from 1.42 to 0.76 ms (A) and 1.56 to 0.83 ms (B) between 0 and 49152, while probe launch `elapsed_ns` stayed at 2.72 and 3.00 ms.

## Interpretation

- **Observed, descriptive:** at dose 0 the slower dual arm took 8–17% longer than the faster serial arm; at 49152 it was within about 3% of it, either side. Solo and serial arms changed much less. This is relief of a dual-execution penalty toward parity. It is **not** demonstrated useful compression: dual ran at about serial time.
- The preregistered claim of a material reduction is neither established nor refuted.
- **Probe:** interval depth of a separate, solo, instrumented binary. It is not measured occupancy of the timed kernel, and nothing here establishes residency during dual rows, SM co-residency, simultaneous issue or partitioning.
- [Inference, untested] A cost that grows with resident compute state under graphics/compute time slicing would produce this pattern without any co-residency.

## Limitations

- **Order and carryover.** Two gates failed. Pairs are adjacent with no washout, so a preceding row's dose may affect the next row.
- **Clocks and DVFS.** Clocks and power were not locked and were sampled only around processes. Solo times differ between restarts and within processes; adjacent pairing limits but does not remove this.
- `skew_ns` is host time from the start of timing until the second `vkQueueSubmit` returns ([host.cpp](pressure/host.cpp)). The skew gate bounds submission delay, not GPU overlap.
- Cache and L1/shared carveout, wave or tail effects and host submission effects remain alternatives. One GPU model and driver, technical restarts, one workload through `VK_NV_cuda_kernel_launch`; not native CUDA or OpenGL, LIBERO or RLinf.

## Verification

- Frozen primary analyzer, `analyze.py` SHA-256 `3188b615…`, recorded before A.
- Independent reducer written separately ([`reduce.py`](dose/independent/reduce.py), SHA-256 `6d153752…`): same labels, probe status and primary values; 663,552 retained words per job matched CPU replay.
- [`compare.py`](dose/independent/compare.py) against the primary: **309 comparisons, 0 discrepancies** (tolerance 1e-12, non-floats exact), after decoding Vulkan's packed driver version `2434253120` to 580.95.05. That decoding was added after a first run reported the two representations as mismatches; no frozen file changed. Exploratory per-contrast cells and dual-over-serial ratios were not compared.
- **Cross-job identity gate**, a supplement added after collection in `compare.py`; `analyze.py` and `reduce.py` are unchanged. They do not by themselves reject a GPU or driver mismatch confined to probe snapshots, so this gate is mandatory when reproducing. It **passed**: all 20 clock snapshots (restarts and probe, before and after, both jobs) report NVIDIA A100-PCIE-40GB and driver 580.95.05, and 19 timing hashes are present and equal, probe files excluded. On failure it exits 1 with `gate.passed` false and compares nothing; neither the results nor the probe proxy may then be accepted. [`test_compare.py`](dose/independent/test_compare.py) passed 6/6 as reported by its author.
- The mandatory offline provenance check passed for both jobs: bundle checksums, `source.tar.gz` against `manifest.sha256`, built files against `build.sha256` and `provenance.json`. Nothing was rebuilt, so source-to-binary correspondence rests on the build-time record. Hashes are self-recorded and unsigned.
- The built binaries and generated sources are not in the repository; repeating the built-file part of the provenance check needs the privately held build tree.

## Evidence and reproduction

Job bundles: [`e10-a-attempt1`](dose/data/e10-a-attempt1/), [`e10-b-attempt1`](dose/data/e10-b-attempt1/) (`source.tar.gz`, manifests, build and analysis hashes, `commands.txt`, logs, raw CSVs, `out/summary.json`). Combined: [`e10-combined.json`](dose/data/e10-combined.json). Independent: [`e10.json`](dose/independent/e10.json), [`compare.json`](dose/independent/compare.json).

| File | SHA-256 |
| --- | --- |
| `source.tar.gz` (identical for A and B) | `033daac0886d8b0839dec1cf9e546453c73ffcb71cb233ca970b575b8a653712` |
| `manifest.sha256` | `d7104d450d6168100c7b52d78e5cc8ccb66433b0e37473f40e5a05759372aa28` |
| `build.sha256` | `fa5193cbab06d634ab43103ac7570809b27a0672601f3e49603a1a882b90b84e` |
| A `SHA256SUMS` | `cec355a4c2bb0d5325a5bb8499506b66f7a8d43ce36d6029365647bcd4f982ab` |
| B `SHA256SUMS` | `93dc650985cfcf7fda835cb4d9d8510f003764f5dd96c9f7a0041479e608f133` |
| `e10-combined.json` | `086daba12d8116fae8309005f88134264190970cc5c262fd695c3d26712d7650` |
| `independent/e10.json` | `9a5869935982f906a849fafb07fb7026b987d3e77d4237e3b007392f990df69e` |
| `independent/compare.json` | `1b6aceaef1ac736551145aa5988afc3ce9f90b3de1ed1ccbed5189a08963ffd0` |
| `independent/compare.py` | `74816562d5b3a5dcf9984d62b6fb10067f13796b74a291533d3c8e9b06b9f5b1` |
| `independent/compare.SHA256SUMS` | `316dd861ef17d8d1f74532be2f1c619ef69d84833409a68249763202fdac0a7b` |

From the repository root:

```sh
(cd research/dose/data/e10-a-attempt1 && shasum -a 256 -c SHA256SUMS results.sha256)
(cd research/dose/data/e10-b-attempt1 && shasum -a 256 -c SHA256SUMS results.sha256)
shasum -a 256 -c research/dose/data/e10-a-attempt1/analysis.sha256
(cd research/dose/data && shasum -a 256 -c results.sha256)
(cd research/dose/independent && shasum -a 256 -c SHA256SUMS compare.SHA256SUMS)
python3 -B research/dose/analyze.py research/dose/data/e10-a-attempt1/out research/dose/data/e10-b-attempt1/out
python3 -B research/dose/independent/reduce.py -o /tmp/e10-independent.json
python3 -B research/dose/independent/compare.py     # mandatory gate; rewrites compare.json
python3 -B research/dose/independent/test_compare.py
```

The two-directory form of `analyze.py` prints the combined result and writes nothing. Collection commands are in each bundle's `commands.txt`; a new collection needs a new experiment ID.

## Next

No further dose tuning. E11 is planned: see [the plan](PLAN.md#next-direction-after-e10).
