#!/usr/bin/env python3
"""E14: judge the fetched job evidence offline (protocol: ../INSTANCE.md).

usage: assess.py EVIDENCE_DIR   (reads run.json and e13a/result.json, prints JSON)
"""
import hashlib
import itertools
import json
import os
import random
import sys

SEED = 1401
BASE = "f494aab"
FACTORS = ("L", "V", "Z", "E")
ORDER = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2)))
random.Random(SEED).shuffle(ORDER)
# Child environment each factor level must produce, by value class.
ENV = {"LD_LIBRARY_PATH": ("L", ("unset", "inherited")),
       "VK_DRIVER_FILES": ("V", ("unset", "nvidia")),
       "MESA_LOADER_DRIVER_OVERRIDE": ("Z", ("unset", "zink")),
       "__EGL_VENDOR_LIBRARY_FILENAMES": ("E", ("unset", "mesa", "mesa+nvidia"))}
DISPLAYS = ("DISPLAY", "WAYLAND_DISPLAY")
COUNTS = ("device_count", "matched_count", "nvidia_count")
NUMERIC = ("instance_result", "enumerate_result") + COUNTS
# Primary arms: no LD_LIBRARY_PATH, NVIDIA-only ICD, Zink; only the EGL selector varies.
PRIMARY = {"E%d" % e: (0, 1, 1, e) for e in (0, 1, 2)}


class Inconclusive(Exception):
    pass


def need(condition, reason):
    if not condition:
        raise Inconclusive(reason)


def integer(value):
    return type(value) is int


def read(directory, name):
    try:
        with open(os.path.join(directory, name), "rb") as f:
            return f.read()
    except OSError:
        raise Inconclusive("unreadable:" + name)


def parse(data, name):
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError:
        raise Inconclusive("malformed:" + name)
    need(isinstance(value, dict), "malformed:" + name)
    return value


def endpoint(probe):
    """What one instance-and-enumeration attempt established about the assigned GPU."""
    if probe["instance_result"] != 0:
        return "instance-failed"
    if probe["enumerate_result"] != 0:
        return "enumeration-failed"
    return {0: "gpu-missing", 1: "available"}.get(probe["matched_count"], "gpu-duplicated")


def consistent(probe):
    """Whether the nulls and counts agree with the two VkResults."""
    created, listed = probe["instance_result"], probe["enumerate_result"]
    counts = [probe[key] for key in COUNTS]
    nothing = counts == [None] * 3 and probe["matched"] is None
    if not integer(created):
        return False
    if created != 0:
        return listed is None and nothing
    if not integer(listed):
        return False
    if listed != 0:
        return nothing
    if not all(integer(n) and n >= 0 for n in counts):
        return False
    devices, matched, nvidia = counts
    return (matched <= devices and nvidia <= devices
            and isinstance(probe["matched"], dict) == (matched == 1))


def check_record(directory, run):
    """Study-wide gates: every one must hold before any arm is compared."""
    need(run.get("study") == "e14" and run.get("schema") == 1, "study")
    need(run.get("seed") == SEED, "seed")
    need(str(run.get("base_revision", "")).startswith(BASE), "base-revision")
    need(run.get("outcome") == "complete", "outcome")
    preflight = run.get("preflight") or {}
    need(preflight.get("status") == "pass" and preflight.get("failed") == [], "preflight")
    trust = run.get("libraries_trust") or {}
    need(all((trust.get(name) or {}).get("status") == "pass"
             for name in ("vulkan_nvidia", "egl_nvidia")), "library-trust")
    environment = run.get("environment") or {}
    need(environment.get("cuda_visible_devices_set") is True, "no-cuda-mask")
    need(environment.get("loader_variables_set") == [], "inherited-selection")
    # Without an inherited value the L=1 level does not exist.
    need(environment.get("ld_library_path_was_set") is True, "no-inherited-library-path")
    discovery = run.get("discovery") or {}
    need(discovery.get("decision") == "pass" and discovery.get("exit_status") == 0
         and discovery.get("timed_out") is False, "discovery")
    data = read(directory, "e13a/result.json")
    need(hashlib.sha256(data).hexdigest() == discovery.get("result_sha256"),
         "hash-mismatch:e13a/result.json")
    need(parse(data, "e13a/result.json").get("decision") == "pass", "discovery")


def check_row(index, row):
    arm = ORDER[index]
    need(row.get("index") == index and tuple(row.get(f) for f in FACTORS) == arm, "row-order")
    env = row.get("env") or {}
    wanted = {name: values[arm[FACTORS.index(f)]] for name, (f, values) in ENV.items()}
    wanted.update(dict.fromkeys(DISPLAYS, "unset"))
    need(env == wanted, "row-env:%d" % index)
    probe = row.get("probe")
    need(isinstance(probe, dict) and probe.get("schema") == "e14.probe.v1"
         and probe.get("status") == "ok" and probe.get("reason") is None
         and tuple(probe.get(f) for f in FACTORS) == arm
         and all(key in probe for key in NUMERIC + ("matched",)), "row-probe:%d" % index)
    need(row.get("exit_status") == 0 and row.get("timed_out") is False,
         "row-process:%d" % index)
    need(probe.get("identity_match") is True, "row-identity:%d" % index)
    need(consistent(probe), "row-contradiction:%d" % index)


def table(rows):
    """Numeric outcomes of whatever rows were recorded, judged or not."""
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        probe = row.get("probe") if isinstance(row.get("probe"), dict) else {}
        line = {key: row.get(key) for key in ("index",) + FACTORS + ("exit_status", "timed_out")}
        line.update((key, probe.get(key)) for key in NUMERIC + ("matched", "status", "reason"))
        line["loader_log"] = row.get("loader_log")
        out.append(line)
    return out


def primary(probes):
    ends = {name: endpoint(probes[arm]) for name, arm in PRIMARY.items()}
    ok = {name: end == "available" for name, end in ends.items()}
    if all(ok.values()):
        verdict = "e13r-failure-not-reproduced"
    elif not any(ok.values()):
        verdict = "common-failure-unresolved"
    elif ok["E0"] and ok["E2"]:
        verdict = "selector-associated-loss"
    else:
        verdict = "mixed"
    strict = {name: ok[name] and probes[arm]["device_count"] == 1 for name, arm in PRIMARY.items()}
    return verdict, {"endpoints": ends, "strict_single_device": strict}


def diagnostics(probes):
    """Single-factor pairs, all other factors equal. Descriptive; never changes the verdict."""
    contrasts = [("L", 0, 0, 1), ("V", 1, 0, 1), ("Z", 2, 0, 1),
                 ("E0-E1", 3, 0, 1), ("E0-E2", 3, 0, 2), ("E1-E2", 3, 1, 2)]
    out = {}
    for name, axis, low, high in contrasts:
        pairs, differ = 0, []
        for arm, probe in sorted(probes.items()):
            if arm[axis] != low:
                continue
            other = arm[:axis] + (high,) + arm[axis + 1:]
            pairs += 1
            sides = [[endpoint(p)] + [p[key] for key in NUMERIC]
                     for p in (probe, probes[other])]
            if sides[0] != sides[1]:
                differ.append({"from": list(arm), "to": list(other),
                               "endpoints": [sides[0][0], sides[1][0]]})
        out[name] = {"pairs": pairs, "differ": differ}
    return out


def assess(directory):
    out = {"study": "e14", "schema": 1, "verdict": "inconclusive", "reason": None,
           "table": [], "primary": None, "diagnostics": None, "e_patterns": None}
    try:
        run = parse(read(directory, "run.json"), "run.json")
        rows = run.get("rows")
        out["table"] = table(rows)
        check_record(directory, run)
        need(run.get("order") == [list(arm) for arm in ORDER], "order")
        need(isinstance(rows, list) and len(rows) == len(ORDER)
             and all(isinstance(row, dict) for row in rows), "row-count")
        for index, row in enumerate(rows):
            check_row(index, row)
    except Inconclusive as stop:
        out["reason"] = str(stop)
        return out
    # Order and row index checks make the 24 arms complete and unique.
    probes = {arm: row["probe"] for arm, row in zip(ORDER, rows)}
    out["verdict"], out["primary"] = primary(probes)
    out["diagnostics"] = diagnostics(probes)
    out["e_patterns"] = {
        "L%dV%dZ%d" % c: "/".join(endpoint(probes[c + (e,)]) for e in (0, 1, 2))
        for c in itertools.product((0, 1), repeat=3)}
    return out


def main(argv):
    if len(argv) != 2:
        sys.exit("usage: assess.py EVIDENCE_DIR")
    print(json.dumps(assess(argv[1]), indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
