#!/usr/bin/env python3
"""Independent offline reduction of E14 attempt 1. Uses raw artifacts only.

Imports nothing from the study's assessor or harness.
Usage: python3 -B reduce.py   (writes result.json next to this file)
"""
import hashlib
import itertools
import json
import random
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "e14-attempt1"
FACTORS = ("L", "V", "Z", "E")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sums(name):
    lines = (DATA / name).read_text().split("\n")
    return {f: h for h, f in (l.split() for l in lines if l)}


raw = (DATA / "out/run.json").read_bytes()
run = json.loads(raw)
disc_raw = (DATA / "out/e13a/result.json").read_bytes()
disc = json.loads(disc_raw)
rows = run["rows"]
base = (DATA / "base-revision").read_text().strip()

expected = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2)))
random.Random(1401).shuffle(expected)
expected = [list(x) for x in expected]


def key(r):
    return tuple(r[f] for f in FACTORS)


def want_env(r):
    return {
        "LD_LIBRARY_PATH": "inherited" if r["L"] else "unset",
        "VK_DRIVER_FILES": "nvidia" if r["V"] else "unset",
        "MESA_LOADER_DRIVER_OVERRIDE": "zink" if r["Z"] else "unset",
        "__EGL_VENDOR_LIBRARY_FILENAMES": ("unset", "mesa", "mesa+nvidia")[r["E"]],
        "DISPLAY": "unset",
        "WAYLAND_DISPLAY": "unset",
    }


def consistent(p):
    n = [p[k] for k in ("device_count", "matched_count", "nvidia_count")]
    if p["instance_result"] != 0:
        return p["enumerate_result"] is None and n == [None] * 3 and p["matched"] is None
    if p["enumerate_result"] != 0:
        return p["matched"] is None
    total, matched, nvidia = n
    return (None not in n and 0 <= matched <= nvidia <= total
            and (p["matched"] is not None) == (matched == 1))


def endpoint(p):
    if p["instance_result"] != 0:
        return "instance-failed"
    if p["enumerate_result"] != 0:
        return "enumeration-failed"
    return {0: "gpu-missing", 1: "available"}.get(p["matched_count"], "gpu-duplicated")


def row_ok(r):
    p = r["probe"]
    return (r["exit_status"] == 0 and r["timed_out"] is False
            and r["stdout_withheld"] is False
            and r["env"] == want_env(r)
            and p["schema"] == "e14.probe.v1" and p["status"] == "ok"
            and p["reason"] is None and key(p) == key(r)
            and p["identity_match"] is True and consistent(p))


with tarfile.open(DATA / "source.tar.gz") as t:
    members = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
manifest = sums("manifest.sha256")
env = run["environment"]
dev = disc["device"]

gates = {
    "seed": run["seed"] == 1401,
    "base_revision": run["base_revision"] == base and base.startswith("f494aab"),
    "preflight": run["preflight"] == {"failed": [], "status": "pass"},
    "discovery": (run["discovery"]["decision"] == disc["decision"] == "pass"
                  and run["discovery"]["exit_status"] == 0
                  and run["discovery"]["timed_out"] is False
                  and run["discovery"]["result_sha256"] == sha(disc_raw)
                  and dev["status"] == "pass" and dev["identity_verified"] is True),
    "library_trust": all(run["libraries_trust"][k]["status"] == "pass"
                         for k in ("vulkan_nvidia", "egl_nvidia")),
    "cuda_mask": env["cuda_visible_devices_set"] is True,
    "no_inherited_loader_variable": env["loader_variables_set"] == [],
    "complete": (run["outcome"], run["stage"], run["reason"])
                == ("complete", "complete", "all-rows-run"),
    "ld_library_path_inherited": env["ld_library_path_was_set"] is True,
    "rows_24_unique_ordered": (len(rows) == len({key(r) for r in rows}) == 24
                               and [list(key(r)) for r in rows] == expected
                               and run["order"] == expected
                               and [r["index"] for r in rows] == list(range(24))),
    "every_row_valid": all(map(row_ok, rows)),
}
study_ok = all(gates.values())

artifacts = {
    "SHA256SUMS": all(sha((DATA / f).read_bytes()) == h
                      for f, h in sums("SHA256SUMS").items()),
    "tar_equals_manifest": (set(members) == set(manifest) | {"manifest.sha256"}
                            and all(sha(members[f]) == h for f, h in manifest.items())),
    "run_records_manifest": run["stage_manifest_sha256"]
                            == sha((DATA / "manifest.sha256").read_bytes()),
    "run_records_probe": run["probe_sha256"] == sums("probe.sha256")["probe"],
    "submitted_record_equals_staged": (DATA / "INSTANCE.submitted.md").read_bytes()
                                      == members["INSTANCE.md"],
    "local_code_equals_staged": all(
        (HERE.parent.parent / f).read_bytes() == members[f]
        for f in manifest if f.startswith("instance/")),
}

table = []
for r in sorted(rows, key=key):
    p = r["probe"]
    table.append({
        **{f: r[f] for f in FACTORS}, "index": r["index"], "endpoint": endpoint(p),
        "instance_result": p["instance_result"], "enumerate_result": p["enumerate_result"],
        "device_count": p["device_count"], "matched_count": p["matched_count"],
        "nvidia_count": p["nvidia_count"],
        "strict_single_device": endpoint(p) == "available" and p["device_count"] == 1,
        "errors": r["loader_log"]["errors"], "warnings": r["loader_log"]["warnings"],
        "matched": p["matched"],
    })
by = {key(r): r for r in table}
OUTCOME = ("endpoint", "instance_result", "enumerate_result",
           "device_count", "matched_count", "nvidia_count")


def out(r):
    return {k: r[k] for k in OUTCOME}


primary = [by[0, 1, 1, e]["endpoint"] == "available" for e in (0, 1, 2)]
if not study_ok:
    verdict = "inconclusive"
else:
    verdict = {(True, False, True): "selector-associated-loss",
               (True, True, True): "e13r-failure-not-reproduced",
               (False, False, False): "common-failure-unresolved"}.get(tuple(primary), "mixed")

contrasts = {}
for i, name, a, b in ((0, "L", 0, 1), (1, "V", 0, 1), (2, "Z", 0, 1),
                      (3, "E", 0, 1), (3, "E", 0, 2), (3, "E", 1, 2)):
    pairs, differing = 0, []
    for k, r in sorted(by.items()):
        if k[i] != a:
            continue
        other = by[k[:i] + (b,) + k[i + 1:]]
        pairs += 1
        if out(r) != out(other):
            differing.append({"at": {f: k[j] for j, f in enumerate(FACTORS) if j != i},
                              str(a): out(r), str(b): out(other)})
    contrasts[f"{name}:{a}-{b}"] = {"pairs": pairs, "differ": len(differing),
                                    "differing": differing}

# Default loader (V=0) against the NVIDIA-only manifest (V=1), by selector level.
default_vs_nvidia = {}
for e in (0, 1, 2):
    cells = {f"V{v}": sorted({json.dumps(out(by[l, v, z, e]), sort_keys=True)
                              for l in (0, 1) for z in (0, 1)}) for v in (0, 1)}
    default_vs_nvidia[f"E{e}"] = {v: [json.loads(x) for x in c] for v, c in cells.items()}

result = {
    "verdict": verdict,
    "gates": gates,
    "artifacts": artifacts,
    "primary_L0V1Z1_available_E012": primary,
    "e13r_closest_L0V1Z1E1": out(by[0, 1, 1, 1]),
    "default_like_L1V0Z0E0": out(by[1, 0, 0, 0]),
    "endpoint_counts": {n: sum(r["endpoint"] == n for r in table)
                        for n in sorted({r["endpoint"] for r in table})},
    "strict_single_device_arms": sum(r["strict_single_device"] for r in table),
    "available_device_counts": sorted({r["device_count"] for r in table
                                       if r["endpoint"] == "available"}),
    "default_vs_nvidia_only": default_vs_nvidia,
    "contrasts": contrasts,
    "table": table,
    "inputs_sha256": {"run.json": sha(raw), "e13a/result.json": sha(disc_raw),
                      "reduce.py": sha(Path(__file__).read_bytes())},
}
(HERE / "result.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({k: v for k, v in result.items() if k not in ("table", "contrasts")}))
for k, c in contrasts.items():
    print(k, f"{c['differ']}/{c['pairs']}", [tuple(d["at"].values()) for d in c["differing"]])
