#!/usr/bin/env python3
"""Independent E10 reducer, written from DOSE.md and the file format described by run.py.

    python3 -B reduce.py [A_DIR B_DIR] [-o summary.json]

Each job directory holds out/, build.sha256 and manifest.sha256, optionally SHA256SUMS and
source.tar.gz (the staged files, named as in the manifest); the defaults are
../data/e10-{a,b}-attempt1. The manifest is reconciled with that archive, or without one with
this repository's files. It does not read analyze.py or its summary. Row parsing, clock checks
and the CPU replay come from the E09 independent reducer (../../pressure/independent). Exit
status is 0 only if both jobs pass every global gate and the combined timing gate.

Files named probe* belong to the diagnostic: their hash failures invalidate only the probe.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
import tarfile
from fractions import Fraction
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
_spec = importlib.util.spec_from_file_location(
    "e09_reduce", RESEARCH / "pressure" / "independent" / "reduce.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

JOBS = ("A", "B")
ARMS = E.ARMS
DUALS = E.DUALS
CONTRASTS = (24576, 40960, 49152)
PRIMARY = 49152
DOSES = (0, 49152, 24576, 40960)
RESTARTS = 4
CYCLES = 10
WARMUP = 2
CONDITIONING = 24
PROBE_CYCLES = 4
WIDTH, BLOCKS = 256, 1024
GFX_ROUNDS, PTX_ROUNDS = 59155, 38568
MATERIAL = Fraction(9, 10)
PLACEBO = (Fraction(9, 10), Fraction(11, 10))
ORDER_LIMIT = Fraction(1, 10)
DUAL_MARGIN = Fraction(1, 20)
SKEW_PASSES = 7
MIN_SMS = 90
LOG_FIELDS = ("index", "phase", "cycle", "pair", "position", "contrast", "order", "block",
              "arm", "seed", "shared")
PROBE_HEADER = "trial,block,bytes,sm0,sm1,t0,t1"
REQUIRED_HASHES = (
    "host", "wide.ptx", "host.gen.cpp", "run.py", "job.sh", "build.sh", "host.patch",
    "../pressure/run.py", "../pressure/host.cpp",
    "../pressure/graphics.cpp", "../pressure/ptx.cpp", "../pressure/common.hpp",
    "../pressure/oracle.hpp", "../queue/run.py", "../queue/analyze.py", "../domain/run.py",
    "../domain/wide.cu", "../domain/wide.frag.spv", "../domain/base.vert.spv")
BUILT = ("host", "wide.ptx", "host.gen.cpp")
PROBE_HASHES = ("probe", "probe.ptx", "probe.cu", "probe.hpp", "probe_ptx.gen.cpp")
DEVICE = re.compile(r'host: device="([^"]+)" api=[\d.]+ driver=(\d+) loader=[\d.]+')


# --- schedule -------------------------------------------------------------------------------

def _row(index, phase, block, arm, seed, shared, cycle=None, pair=None, position=None,
         contrast=None, order=None):
    return {"index": index, "phase": phase, "cycle": cycle, "pair": pair, "position": position,
            "contrast": contrast, "order": order, "block": block, "arm": arm, "seed": seed,
            "width": WIDTH, "blocks": BLOCKS, "gfx_rounds": GFX_ROUNDS,
            "ptx_rounds": PTX_ROUNDS, "path": "deferred", "shared": shared}


def restart_rows(job_index, restart):
    rng = random.Random(10000 + 100 * job_index + restart)
    rows = []
    for i in range(CONDITIONING):
        rows.append(_row(i, "conditioning", 100 + i, "dual_gp", rng.getrandbits(32),
                         PRIMARY if i % 2 else 0))
    cells = [(contrast, arm) for contrast in CONTRASTS for arm in ARMS]
    first = {}
    for cell in cells:
        warm, measured = [True, False], [True] * 4 + [False] * 4
        rng.shuffle(warm)
        rng.shuffle(measured)
        first[cell] = warm + measured
    for cycle in range(CYCLES):
        order = cells[:]
        rng.shuffle(order)
        for pair, (contrast, arm) in enumerate(order):
            seed = rng.getrandbits(32)
            treated = first[contrast, arm][cycle]
            for position, dose in enumerate((contrast, 0) if treated else (0, contrast)):
                rows.append(_row(len(rows), "warmup" if cycle < WARMUP else "measured", cycle,
                                 arm, seed, dose, cycle, pair, position, contrast,
                                 "treatment_first" if treated else "control_first"))
    return rows


def probe_rows(job_index):
    rng = random.Random(10000 + 100 * job_index + RESTARTS)
    rows = []
    for cycle in range(PROBE_CYCLES):
        seed = rng.getrandbits(32)
        for k in range(len(DOSES)):
            rows.append(_row(len(rows), "probe", cycle, "ptx", seed,
                             DOSES[(cycle + k) % len(DOSES)], cycle))
    return rows


def plan(job):
    j = JOBS.index(job)
    return {"study": "e10", "job": job, "job_index": j,
            "restarts": [{"restart": r, "rng_seed": 10000 + 100 * j + r, "rows": restart_rows(j, r)}
                         for r in range(RESTARTS)],
            "probe": {"rng_seed": 10000 + 100 * j + RESTARTS, "rows": probe_rows(j)}}


def request(row):
    return tuple(row[name] for name in E.FIELDS[:9])


# --- one process ----------------------------------------------------------------------------

def diagnostic(name):
    return name.rsplit("/", 1)[-1].startswith("probe")


def check_stderr(text, name, module, sides, problems, devices):
    lines = text.splitlines()
    found = [m.groups() for m in map(DEVICE.fullmatch, lines) if m]
    if len(found) != 1:
        problems.append(f"{name}: stderr lacks one GPU name and driver line")
    devices.update(found)
    need = ["host: uuid_match=1", "host: cuda_shared_per_block=49152",
            f"host: backend=embedded launch=VK_NV_cuda_kernel_launch module={module} "
            "function=chain output=host_coherent wait=fence"]
    need += [f"host: wrong_seed_rejected side={side}" for side in sides]
    for line in need:
        if line not in lines:
            problems.append(f"{name}: stderr lacks '{line}'")
    if not any(l.startswith("host: cuda_cc=8.0 ") for l in lines):
        problems.append(f"{name}: compute capability is not 8.0")
    flags = {int(m[1]): int(m[2], 16) for m in
             (re.fullmatch(r"host: queue_family index=(\d+) flags=0x([0-9a-f]+) count=\d+", l)
              for l in lines) if m}
    chosen = [m for m in map(E.CHOSEN.fullmatch, lines) if m]
    # bit 0 graphics, bit 1 compute
    if (len(chosen) != 1 or not flags.get(int(chosen[0][1]), 0) & 1
            or flags.get(int(chosen[0][2]), 0) & 3 != 2):
        problems.append(f"{name}: ptx queue is not a compute-only family beside a graphics one")
    for line in lines:
        if line.startswith(("host: wrong_seed_accepted", "host: output mismatch",
                            "host: bad input line", "host: probe record missing")):
            problems.append(f"{name}: forbidden stderr '{line}'")


def check_log(text, name, schedule, problems):
    lines = text.splitlines()
    if not lines or lines[0] != ",".join(LOG_FIELDS) + ",sent_ns,received_ns":
        problems.append(f"{name}: log header")
        return
    if len(lines) - 1 != len(schedule):
        problems.append(f"{name}: {len(lines) - 1} log rows, expected {len(schedule)}")
    last = 0
    for number, (line, row) in enumerate(zip(lines[1:], schedule)):
        f = line.split(",")
        want = ["" if row[n] is None else str(row[n]) for n in LOG_FIELDS]
        try:
            sent, received = int(f[-2]), int(f[-1])
        except (ValueError, IndexError):
            problems.append(f"{name} log row {number + 1}: times")
            continue
        if f[:-2] != want or not last <= sent <= received:
            problems.append(f"{name} log row {number + 1}: order, fields or times")
        last = received


def load_process(out, name, record, schedule, problems, replays, devices):
    """CSV rows aligned with the schedule; None where missing or not answering its request."""
    probe = name == "probe"
    rows = [None] * len(schedule)
    record = record or {}
    raw = {}
    for suffix in ("csv", "stderr", "log.csv"):
        try:
            raw[suffix] = (out / f"{name}.{suffix}").read_bytes()
        except OSError as error:
            problems.append(f"{name}.{suffix}: {type(error).__name__}")
            return rows
        if record.get(f"{suffix}_sha256") != hashlib.sha256(raw[suffix]).hexdigest():
            problems.append(f"{name}: {suffix} hash differs from status.json")
    if (record.get("exit") != 0 or record.get("argv") != ["./probe" if probe else "./host"]
            or record.get("rows") != len(schedule)):
        problems.append(f"{name}: exit, argv or row count in status.json")
    for when in ("clocks_before", "clocks_after"):
        E.check_clocks(record.get(when), f"{name} {when}", problems)
    check_stderr(raw["stderr"].decode(errors="replace"), name,
                 "probe.ptx" if probe else "wide.ptx", ("ptx",) if probe else ("gfx", "ptx"),
                 problems, devices)
    check_log(raw["log.csv"].decode(errors="replace"), name, schedule, problems)

    lines = raw["csv"].decode(errors="replace").splitlines()
    if not lines or lines[0] != E.HEADER:
        problems.append(f"{name}: CSV header")
        return rows
    if len(lines) - 1 != len(schedule):
        problems.append(f"{name}: {len(lines) - 1} CSV rows, expected {len(schedule)}")
    for number, (line, want) in enumerate(zip(lines[1:], schedule)):
        where = f"{name} row {number + 1}"
        try:
            row = E.parse(line)
        except ValueError as error:
            problems.append(f"{where}: {error}")
            continue
        if request(row) != request(want):
            problems.append(f"{where}: schedule mismatch")
            continue
        gfx, ptx = E.active_sides(row["arm"])
        words = row.pop("words")
        elapsed, ready, skew = row["elapsed_ns"], row["ready_ns"], row["skew_ns"]
        bad = []
        if (row["gfx_checked"], row["ptx_checked"]) != (WIDTH * WIDTH * gfx, BLOCKS * 256 * ptx):
            bad.append("checked counts")
        if (elapsed <= 0 or ready < elapsed or skew > elapsed or (not gfx and ready != elapsed)
                or (skew and row["arm"] not in DUALS)):
            bad.append("timing fields")
        if len(words) != 256 * (gfx + ptx):
            bad.append("word count")
        else:
            if gfx:
                replays.append((where, "gfx", row["seed"] ^ 0x80000000, row["gfx_rounds"], WIDTH,
                                words[:256]))
            if ptx:
                replays.append((where, "ptx", row["seed"], row["ptx_rounds"], 256, words[-256:]))
        if bad:
            problems.append(f"{where}: {', '.join(bad)}")
        else:
            rows[number] = row
    return rows


# --- estimands ------------------------------------------------------------------------------

def restart_values(schedule, rows):
    """Primary statistic, secondary ratios and the three validity gates of one restart."""
    pairs, solo, skews = {}, {}, {}
    for s, row in zip(schedule, rows):
        if row is None or s["phase"] != "measured" or s["contrast"] != PRIMARY:
            continue
        arm, dose = s["arm"], s["shared"]
        pairs.setdefault((arm, s["cycle"]), {"order": s["order"]})[dose] = row["ready_ns"]
        if arm in ("gfx", "ptx"):
            solo.setdefault((arm, dose), []).append(row["elapsed_ns"])
        if arm in DUALS:
            skews.setdefault((arm, dose), []).append(row["skew_ns"])

    ratios = {arm: [] for arm in ARMS}
    for (arm, _), pair in pairs.items():
        if 0 in pair and PRIMARY in pair:
            ratios[arm].append((pair["order"], Fraction(pair[PRIMARY], pair[0])))
    complete = {arm: len(v) == CYCLES - WARMUP for arm, v in ratios.items()}
    medians = {arm: median(r for _, r in ratios[arm]) if complete[arm] else None for arm in ARMS}

    skew_passes = {}
    for arm in DUALS:
        for dose in (0, PRIMARY):
            gfx, ptx, values = solo.get(("gfx", dose)), solo.get(("ptx", dose)), skews.get((arm, dose))
            if all(v and len(v) == CYCLES - WARMUP for v in (gfx, ptx, values)):
                limit = min(Fraction(median(map(Fraction, gfx))), Fraction(median(map(Fraction, ptx))))
                skew_passes[f"{arm}@{dose}"] = sum(10 * s < limit for s in values)
            else:
                skew_passes[f"{arm}@{dose}"] = None

    order_gap = {}
    for arm in DUALS:
        split = [[r for o, r in ratios[arm] if o == name]
                 for name in ("treatment_first", "control_first")]
        order_gap[arm] = (abs(median(split[0]) - median(split[1]))
                          if complete[arm] and all(len(s) == 4 for s in split) else None)

    placebo = medians["gfx"]
    gates = {
        "skew": all(v is not None and v >= SKEW_PASSES for v in skew_passes.values()),
        "placebo": placebo is not None and PLACEBO[0] <= placebo <= PLACEBO[1],
        "order": all(v is not None and v <= ORDER_LIMIT for v in order_gap.values()),
    }
    dual = [medians[a] for a in DUALS]
    other = [medians[a] for a in ("gp", "pg", "ptx")]
    statistic = max(dual) if None not in dual else None
    specific = (statistic <= min(other) - DUAL_MARGIN
                if statistic is not None and None not in other else None)
    return {"statistic": statistic, "ratios": medians, "skew_passes": skew_passes,
            "order_gap": order_gap, "gates": gates, "dual_specific": specific}


def job_label(restarts, failed):
    if failed or len(restarts) != RESTARTS or any(
            r["statistic"] is None or not all(r["gates"].values()) for r in restarts):
        return "Inconclusive"
    low = sum(r["statistic"] <= MATERIAL for r in restarts)
    return "Material" if low == RESTARTS else "Not material" if low == 0 else "Mixed"


def combine(labels):
    if "Inconclusive" in labels:
        return "Inconclusive"
    return labels[0] if len(set(labels)) == 1 else "Mixed"


def max_depth(intervals):
    """Maximum depth of half-open [t0, t1) intervals: at a tie the end is processed first."""
    depth = best = 0
    for _, step in sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals]):
        depth += step
        best = max(best, depth)
    return best


def probe_depths(text, schedule, problems):
    """Median per-SM maximum depth of each launch, None where the launch is invalid."""
    lines = text.splitlines()
    depths = [None] * len(schedule)
    if not lines or lines[0] != PROBE_HEADER:
        problems.append("probe.blocks.csv: header")
        return depths
    launches = [{} for _ in schedule]
    bad = set()
    for number, line in enumerate(lines[1:], 2):
        f = line.split(",")
        if len(f) != 7 or not all(v.isascii() and v.isdigit() for v in f):
            problems.append(f"probe.blocks.csv line {number}: malformed")
            return depths
        trial, block, size, sm0, sm1, t0, t1 = map(int, f)
        if trial >= len(schedule) or block >= BLOCKS or block in launches[trial]:
            problems.append(f"probe.blocks.csv line {number}: unexpected or repeated record")
            return depths
        launches[trial][block] = (sm0, t0, t1)
        if size != schedule[trial]["shared"] or sm0 != sm1 or t1 <= t0:
            bad.add(trial)
    for trial, records in enumerate(launches):
        sms = {}
        for sm, t0, t1 in records.values():
            sms.setdefault(sm, []).append((t0, t1))
        if len(records) != BLOCKS or len(sms) < MIN_SMS or trial in bad:
            problems.append(f"probe trial {trial}: {len(records)} blocks, {len(sms)} SMs"
                            + (", bytes, SM or time check failed" if trial in bad else ""))
        else:
            depths[trial] = median(Fraction(max_depth(v)) for v in sms.values())
    return depths


def probe_status(jobs):
    """jobs: [{'valid': bool, 'launches': [(dose, depth)]}], one per job."""
    if len(jobs) != len(JOBS) or not all(j["valid"] for j in jobs):
        return "Inconclusive"
    ok = all(depth >= 5 if dose == 0 else depth <= 3 if dose == PRIMARY else True
             for j in jobs for dose, depth in j["launches"])
    return "Supported" if ok else "Unsupported"


# --- one job --------------------------------------------------------------------------------

def read_sums(path, problems):
    """{name: digest} of a sha256sum listing."""
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        problems.append(f"{path.name}: {type(error).__name__}")
        return {}
    return {name.lstrip("*"): digest for digest, name in
            (line.split(maxsplit=1) for line in lines if line)}


def archive_digests(path, problems):
    """{member name: digest} of the staged-source archive."""
    try:
        with tarfile.open(path) as archive:
            return {m.name[2:] if m.name.startswith("./") else m.name:
                    hashlib.sha256(archive.extractfile(m).read()).hexdigest()
                    for m in archive if m.isfile()}
    except (OSError, tarfile.TarError) as error:
        problems.append(f"{path.name}: {type(error).__name__}")
        return {}


def check_hashes(directory, hashes, problems, probe_problems):
    """Reconcile run, build and staged hashes; return the source the manifest was checked against."""
    def report(name, text):
        (probe_problems if diagnostic(name) else problems).append(f"{name}: {text}")

    built = read_sums(directory / "build.sha256", problems)
    staged = read_sums(directory / "manifest.sha256", problems)
    for name in REQUIRED_HASHES + PROBE_HASHES:
        if not re.fullmatch(r"[0-9a-f]{64}", str(hashes.get(name))):
            report(name, "no hash in provenance.json")
        source = name[3:] if name.startswith("../") else "dose/" + name
        if name not in BUILT + ("probe", "probe.ptx", "probe_ptx.gen.cpp") and source not in staged:
            report(source, "not in manifest.sha256")
    for name in BUILT:
        if name not in built:
            report(name, "not in build.sha256")
    for name, digest in built.items():
        if name in hashes and hashes[name] != digest:
            report(name, "run hash differs from build.sha256")
        if (directory / name).is_file() and E.sha(directory / name) != digest:
            report(name, "bundled file differs from build.sha256")
    archive = directory / "source.tar.gz"
    members = archive_digests(archive, problems) if archive.exists() else None
    for name, digest in staged.items():
        key = name[5:] if name.startswith("dose/") else "../" + name
        if key in hashes and hashes[key] != digest:
            report(name, "run hash differs from manifest.sha256")
        if members is None:
            source = RESEARCH / name
            found = E.sha(source) if source.is_file() else None
        else:
            found = members.get(name)
        if found != digest:
            report(name, "differs from the manifest in "
                   + ("the repository" if members is None else archive.name))
    return "repository" if members is None else archive.name


def check_bundle(directory, problems, probe_problems):
    """SHA256SUMS of an evidence bundle, if any."""
    path = directory / "SHA256SUMS"
    if not path.exists():
        return 0
    listed = read_sums(path, problems)
    for name, digest in listed.items():
        if not (directory / name).is_file() or E.sha(directory / name) != digest:
            (probe_problems if diagnostic(name) else problems).append(f"SHA256SUMS mismatch: {name}")
    return len(listed)


def analyze_job(directory, job):
    out = directory / "out"
    problems, probe_problems, replays, probe_replays = [], [], [], []
    expected = plan(job)
    status = E.load_json(out / "status.json", problems)
    provenance = E.load_json(out / "provenance.json", problems)
    schedule = E.load_json(out / "schedule.json", problems)

    if (status.get("study") != "e10" or status.get("job") != job
            or status.get("complete") is not True or status.get("error") is not None):
        problems.append("status.json: not a complete, error-free run of this job")
    records = {p.get("name"): p for p in status.get("processes", [])}
    names = [p.get("name") for p in status.get("processes", [])]
    restart_names = [f"restart{r}" for r in range(RESTARTS)]
    if names[:RESTARTS] != restart_names or names[RESTARTS:] not in ([], ["probe"]):
        problems.append(f"status.json: processes {names}")

    if schedule != expected:
        problems.append("schedule.json: differs from the reconstructed schedule")
    try:
        digest = E.sha(out / "schedule.json")
    except OSError:
        digest = None
    if provenance.get("schedule_sha256") != digest:
        problems.append("provenance.json: schedule hash differs")
    protocol = {"restarts": RESTARTS, "cycles": CYCLES, "warmup_cycles": WARMUP,
                "conditioning_rows": CONDITIONING, "contrasts": list(CONTRASTS),
                "probe_cycles": PROBE_CYCLES, "probe_doses": list(DOSES), "width": WIDTH,
                "blocks": BLOCKS, "gfx_rounds": GFX_ROUNDS, "ptx_rounds": PTX_ROUNDS,
                "path": "deferred"}
    if (provenance.get("study"), provenance.get("job")) != ("e10", job) \
            or provenance.get("protocol") != protocol:
        problems.append("provenance.json: study, job or protocol differs")
    hashes = provenance.get("sha256")
    hashes = hashes if isinstance(hashes, dict) else {}
    reconciled = check_hashes(directory, hashes, problems, probe_problems)
    bundled = check_bundle(directory, problems, probe_problems)
    devices = set()

    restarts = []
    for r, entry in enumerate(expected["restarts"]):
        rows = load_process(out, restart_names[r], records.get(restart_names[r]), entry["rows"],
                            problems, replays, devices)
        restarts.append(restart_values(entry["rows"], rows))
    replayed = E.replay(replays, problems)
    if len(devices) > 1:
        problems.append("GPU name or driver differs between timing processes")

    probe = expected["probe"]["rows"]
    if status.get("probe") != {"complete": True, "error": None}:
        probe_problems.append(f"status.json: probe {status.get('probe')}")
    launches = []
    if "probe" in records:
        load_process(out, "probe", records["probe"], probe, probe_problems, probe_replays, set())
        E.replay(probe_replays, probe_problems)
        try:
            raw = (out / "probe.blocks.csv").read_bytes()
        except OSError as error:
            probe_problems.append(f"probe.blocks.csv: {type(error).__name__}")
        else:
            if records["probe"].get("blocks.csv_sha256") != hashlib.sha256(raw).hexdigest():
                probe_problems.append("probe: blocks.csv hash differs from status.json")
            depths = probe_depths(raw.decode(errors="replace"), probe, probe_problems)
            launches = [(row["shared"], depth) for row, depth in zip(probe, depths)]
    else:
        probe_problems.append("probe: no process record")

    return {
        "label": job_label(restarts, problems),
        "global_problems": problems, "replay": replayed, "bundle_files": bundled,
        "manifest_checked_against": reconciled, "device": sorted(devices),
        "restarts": restarts,
        "probe": {"valid": (not probe_problems and len(launches) == len(probe)
                            and all(depth is not None for _, depth in launches)),
                  "problems": probe_problems, "launches": launches},
        "hashes": hashes,
    }


def analyze(directories):
    jobs = {job: analyze_job(Path(d), job) for job, d in zip(JOBS, directories)}
    combined_problems = []
    a, b = (jobs[j].pop("hashes") for j in JOBS)
    changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    timing = [k for k in changed if not diagnostic(k)]
    if timing:
        combined_problems.append(f"timing files differ between jobs: {timing}")
    if jobs["A"]["device"] != jobs["B"]["device"]:
        combined_problems.append("GPU name or driver differs between jobs")
    label = "Inconclusive" if combined_problems else combine([jobs[j]["label"] for j in JOBS])
    if len(timing) != len(changed):
        for j in JOBS:
            jobs[j]["probe"]["valid"] = False
            jobs[j]["probe"]["problems"].append("diagnostic files differ between jobs")
    specific = None
    if label == "Material":
        specific = ("attributed" if all(r["dual_specific"] for j in JOBS
                                        for r in jobs[j]["restarts"]) else "not attributed")
    return {"combined": label, "dual_specific": specific,
            "probe": probe_status([jobs[j]["probe"] for j in JOBS]),
            "combined_problems": combined_problems, "jobs": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", nargs="*", type=Path, metavar="DIR",
                        help="job A and job B data directories")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if len(args.directories) not in (0, 2):
        parser.error("give both job directories or neither")
    result = analyze(args.directories
                     or [HERE.parent / "data" / f"e10-{j.lower()}-attempt1" for j in JOBS])
    # exact ratios decide; the report rounds them only by float conversion
    text = json.dumps(result, indent=1, default=float) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        sys.stdout.write(text)
    sys.exit(1 if result["combined_problems"]
             or any(j["global_problems"] for j in result["jobs"].values()) else 0)


if __name__ == "__main__":
    main()
