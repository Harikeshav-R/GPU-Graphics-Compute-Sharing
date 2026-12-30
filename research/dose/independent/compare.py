#!/usr/bin/env python3
"""Compare the locked independent e10.json with the primary summaries.

    python3 -B compare.py [DATA_DIR OUT_JSON]     default ../data and compare.json

First applies the supplemental offline gate cross_job_timing_identity, which neither frozen
analyzer enforces in full: every before/after clock snapshot of restarts 0-3 and the probe,
in both jobs, names one GPU and driver, and both jobs carry identical timing-file hashes
(files named probe* excluded). If it fails, nothing is compared and no result is accepted.

Then reads e10-{a,b}-attempt1/out/{summary.json,*.stderr,probe.blocks.csv} and
e10-combined.json. Floats must agree within 1e-12, everything else exactly. Primary
per-contrast "cells" and serial ratios are exploratory and not compared. Exit status 1 on a
failed gate or any discrepancy.
"""
import csv
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-12
counts, discrepancies = Counter(), []

_spec = importlib.util.spec_from_file_location("e10_reduce", HERE / "reduce.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def snapshot_identity(snapshot):
    """(GPU name, driver version) of one nvidia-smi clock snapshot, or None."""
    try:
        header, values = csv.reader(snapshot["output"].splitlines(), skipinitialspace=True)
        row = dict(zip(header, values))
        found = (row["name"].strip(), row["driver_version"].strip())
        return found if snapshot["exit"] == 0 and len(header) == len(values) and all(found) else None
    except (KeyError, TypeError, ValueError, AttributeError, csv.Error):
        return None


def identity_gate(data):
    problems, identities, hashes, snapshots = [], {}, {}, 0
    for job in M.JOBS:
        out = data / f"e10-{job.lower()}-attempt1" / "out"
        status = M.E.load_json(out / "status.json", problems)
        records = {p.get("name"): p for p in status.get("processes", [])}
        for process in [f"restart{r}" for r in range(M.RESTARTS)] + ["probe"]:
            for when in ("clocks_before", "clocks_after"):
                where = f"job {job} {process} {when}"
                found = snapshot_identity(records.get(process, {}).get(when))
                if found is None:
                    problems.append(f"{where}: no GPU name and driver")
                else:
                    snapshots += 1
                    identities.setdefault(found, []).append(where)
        sha = M.E.load_json(out / "provenance.json", problems).get("sha256")
        sha = sha if isinstance(sha, dict) else {}
        hashes[job] = {k: v for k, v in sha.items() if not M.diagnostic(k)}
    if len(identities) > 1:
        rarest = min(identities.values(), key=len)
        problems.append(f"GPU name or driver differs: {sorted(identities)}, e.g. at {rarest[0]}")
    a, b = (hashes[job] for job in M.JOBS)
    timing = sorted(set(M.REQUIRED_HASHES) | set(a) | set(b))
    for name in timing:
        if not a.get(name) or not b.get(name):
            problems.append(f"timing hash missing: {name}")
        elif a[name] != b[name]:
            problems.append(f"timing hash differs between jobs: {name}")
    return {"name": "cross_job_timing_identity", "passed": not problems,
            "snapshots": snapshots, "timing_hashes": len(timing),
            "gpu": sorted(map(list, identities)), "problems": problems}


def same(group, where, mine, primary):
    counts[group] += 1
    if isinstance(mine, float) or isinstance(primary, float):
        ok = (mine is not None and primary is not None
              and math.isclose(mine, primary, rel_tol=0, abs_tol=TOLERANCE))
    else:
        ok = mine == primary
    if not ok:
        discrepancies.append({"where": where, "independent": mine, "primary": primary})


def load(path):
    return json.loads(path.read_text())


def finish(out_json, gate):
    result = {"gate": gate, "tolerance": TOLERANCE, "comparisons": dict(counts),
              "total": sum(counts.values()), "discrepancies": discrepancies}
    out_json.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    sys.exit(0 if gate["passed"] and not discrepancies else 1)


def main():
    if len(sys.argv) not in (1, 3):
        sys.exit("usage: python3 -B compare.py [DATA_DIR OUT_JSON]")
    DATA, out_json = (map(Path, sys.argv[1:]) if len(sys.argv) == 3
                      else (HERE.parent / "data", HERE / "compare.json"))
    gate = identity_gate(DATA)
    if not gate["passed"]:
        finish(out_json, gate)
    mine = load(HERE / "e10.json")
    combined = load(DATA / "e10-combined.json")
    same("labels", "combined verdict", mine["combined"], combined["verdict"])
    same("labels", "combined dual_specific", mine["dual_specific"], combined["dual_specific"])
    same("labels", "combined probe", mine["probe"].lower(), combined["probe"].lower())
    same("controls", "combined reasons", mine["combined_problems"], combined["reasons"])
    same("controls", "combined probe reasons", [], combined["probe_reasons"])
    listed = {j["job"]: j for j in combined["jobs"]}

    for job, ours in mine["jobs"].items():
        out = DATA / f"e10-{job.lower()}-attempt1" / "out"
        theirs = load(out / "summary.json")
        at = f"job {job}"
        same("labels", f"{at} verdict", ours["label"], theirs["verdict"])
        same("labels", f"{at} combined-listed verdict", ours["label"], listed[job]["verdict"])
        same("labels", f"{at} dual_specific", None, theirs["dual_specific"])
        probe_label = mine["probe"].lower()  # both jobs share it when Supported
        same("labels", f"{at} probe", probe_label, theirs["probe"]["status"])
        same("controls", f"{at} global reasons", ours["global_problems"], theirs["reasons"])
        same("controls", f"{at} probe reasons", ours["probe"]["problems"],
             theirs["probe"]["reasons"])
        same("controls", f"{at} anomalies", [], theirs["anomalies"])
        # e10.json holds Vulkan's packed NVIDIA driverVersion (10.8.8.6 bits), the primary
        # holds nvidia-smi's string.
        decoded = [[name, "%d.%02d.%02d" % (v >> 22, v >> 14 & 255, v >> 6 & 255)]
                   for name, v in ((name, int(packed)) for name, packed in ours["device"])]
        same("identity", f"{at} gpu", decoded, theirs["identity"]["gpu"])
        same("identity", f"{at} hashes", load(out / "provenance.json")["sha256"],
             theirs["identity"]["sha256"])
        for process in [f"restart{r}" for r in range(4)] + ["probe"]:
            lines = (out / f"{process}.stderr").read_text().splitlines()
            sides = ("ptx",) if process == "probe" else ("gfx", "ptx")
            same("controls", f"{at} {process} wrong-seed rejections",
                 sorted(l for l in lines if l.startswith("host: wrong_seed_")),
                 [f"host: wrong_seed_rejected side={s}" for s in sides])

        same("coverage", f"{at} restarts", len(ours["restarts"]), len(theirs["restarts"]))
        for r, (a, b) in enumerate(zip(ours["restarts"], theirs["restarts"])):
            where = f"{at} restart {r}"
            same("primary", f"{where} statistic", a["statistic"], b["primary"])
            same("primary", f"{where} material", a["statistic"] <= 0.9, b["material"])
            for arm in ("dual_gp", "dual_pg"):
                same("primary", f"{where} {arm}", a["ratios"][arm], b["primary_by_order"][arm])
                order = b["order_effect"][arm]
                gap = abs(order["treatment_first"] - order["control_first"])
                same("gates", f"{where} {arm} order gap", a["order_gap"][arm], gap)
                for dose in ("0", "49152"):
                    same("gates", f"{where} {arm}@{dose} skew passes",
                         a["skew_passes"][f"{arm}@{dose}"], b["skew_passes"][arm][dose])
            for arm in ("gp", "pg", "ptx"):
                same("primary", f"{where} {arm}", a["ratios"][arm], b["comparators"][arm])
            same("gates", f"{where} placebo", a["ratios"]["gfx"], b["placebo"])
            same("primary", f"{where} dual_specific", a["dual_specific"], b["dual_specific"])
            failed = {"placebo": any("placebo" in f for f in b["failures"]),
                      "order": any("order effect" in f for f in b["failures"]),
                      "skew": any("skew" in f for f in b["failures"])}
            for name, passed in a["gates"].items():
                same("gates", f"{where} {name} gate", passed, not failed[name])

        sms = {}
        for line in (out / "probe.blocks.csv").read_text().splitlines()[1:]:
            f = line.split(",")
            sms.setdefault(int(f[0]), set()).add(f[3])
        launches = theirs["probe"]["launches"]
        same("coverage", f"{at} probe launches", len(ours["probe"]["launches"]), len(launches))
        for trial, ((dose, depth), b) in enumerate(zip(ours["probe"]["launches"], launches)):
            where = f"{at} probe trial {trial}"
            same("depth", f"{where} cycle", trial // 4, b["cycle"])
            same("depth", f"{where} dose", dose, b["dose"])
            same("depth", f"{where} depth", float(depth), float(b["median_max_depth"]))
            same("depth", f"{where} SMs", len(sms[trial]), b["sms"])

    finish(out_json, gate)


if __name__ == "__main__":
    main()
