#!/usr/bin/env python3
"""Tests of the independent E10 reducer. python3 -B test_reduce.py"""
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _load("e10_reduce", HERE / "reduce.py")


def rows_for(schedule, ready=lambda s: 1000000 if s["shared"] == 0 else 800000):
    return [{"ready_ns": ready(s), "elapsed_ns": ready(s),
             "skew_ns": 100 if s["arm"].startswith("dual") else 0} for s in schedule]


class ScheduleTest(unittest.TestCase):
    def test_matches_the_collection_driver(self):
        driver = _load("e10_run", HERE.parent / "run.py")
        for job in M.JOBS:
            self.assertEqual(M.plan(job), driver.schedule(job))


class GateTest(unittest.TestCase):
    schedule = M.restart_rows(0, 0)

    def values(self, rows):
        return M.restart_values(self.schedule, rows)

    def test_inclusive_material_threshold_and_dual_margin(self):
        def ready(s):
            if not s["shared"]:
                return 1000000
            return 900000 if s["arm"].startswith("dual") else 950000 if s["arm"] != "gfx" else 1100000

        r = self.values(rows_for(self.schedule, ready))
        self.assertEqual(r["statistic"], Fraction(9, 10))
        self.assertTrue(all(r["gates"].values()))  # placebo exactly 1.10
        self.assertTrue(r["dual_specific"])  # margin exactly 0.05
        self.assertEqual(M.job_label([r] * 4, []), "Material")
        self.assertEqual(M.job_label([r] * 4, ["global"]), "Inconclusive")

    def test_missing_pair_is_inconclusive(self):
        rows = rows_for(self.schedule)
        i = next(i for i, s in enumerate(self.schedule)
                 if (s["phase"], s["arm"], s["contrast"]) == ("measured", "dual_pg", M.PRIMARY))
        rows[i] = None
        r = self.values(rows)
        self.assertIsNone(r["statistic"])
        self.assertEqual(M.job_label([r] * 4, []), "Inconclusive")

    def test_skew_is_strict_and_allows_one_failure(self):
        def skewed(count):
            rows, left = rows_for(self.schedule), count
            for s, row in zip(self.schedule, rows):
                if (left and s["phase"] == "measured" and s["arm"] == "dual_gp"
                        and s["contrast"] == M.PRIMARY and s["shared"] == 0):
                    row["skew_ns"], left = 100000, left - 1  # 10 * skew == solo median
            return self.values(rows)["gates"]["skew"]

        self.assertTrue(skewed(1))
        self.assertFalse(skewed(2))

    def test_treatment_order_carryover(self):
        def ready(s):
            if not s["shared"]:
                return 1000000
            return 800000 if s["order"] == "control_first" else 910000

        r = self.values(rows_for(self.schedule, ready))
        self.assertFalse(r["gates"]["order"])

    def test_labels(self):
        self.assertEqual(M.combine(["Material", "Material"]), "Material")
        self.assertEqual(M.combine(["Material", "Not material"]), "Mixed")
        self.assertEqual(M.combine(["Mixed", "Inconclusive"]), "Inconclusive")


class ProbeTest(unittest.TestCase):
    schedule = M.probe_rows(0)

    def records(self, per_sm=None, override=None):
        lines = [M.PROBE_HEADER]
        for trial, row in enumerate(self.schedule):
            depth = per_sm or (3 if row["shared"] == M.PRIMARY else 5)
            for block in range(M.BLOCKS):
                sm, slot = block % 100, block // 100
                t0 = 100 * (slot // depth) + 1  # waves of `depth`, touching end to start
                f = [trial, block, row["shared"], sm, sm, t0, t0 + 100]
                if override:
                    override(f)
                lines.append(",".join(map(str, f)))
        return "\n".join(lines) + "\n"

    def test_interval_ties_and_thresholds(self):
        problems = []
        depths = M.probe_depths(self.records(), self.schedule, problems)
        self.assertEqual(problems, [])
        launches = [(s["shared"], d) for s, d in zip(self.schedule, depths)]
        self.assertEqual({d for dose, d in launches if dose == M.PRIMARY}, {3})
        job = {"valid": True, "launches": launches}
        self.assertEqual(M.probe_status([job, job]), "Supported")
        deep = {"valid": True, "launches": [(M.PRIMARY, 4)]}
        self.assertEqual(M.probe_status([job, deep]), "Unsupported")
        self.assertEqual(M.probe_status([job, {"valid": False, "launches": []}]), "Inconclusive")

    def test_allocation_mismatch_and_missing_block(self):
        def wrong(f):
            if f[0] == 1 and f[1] == 0:
                f[2] = 0

        for text in (self.records(override=wrong),
                     "\n".join(self.records().splitlines()[:-1]) + "\n"):
            problems = []
            depths = M.probe_depths(text, self.schedule, problems)
            self.assertEqual(sum(d is None for d in depths), 1)
            self.assertTrue(problems)


    def test_fewer_than_90_sms_is_invalid(self):
        def fold(f):
            if f[0] == 0:
                f[3] = f[4] = f[3] % 89

        problems = []
        depths = M.probe_depths(self.records(override=fold), self.schedule, problems)
        self.assertIsNone(depths[0])
        self.assertEqual(len(problems), 1)


class BundleTest(unittest.TestCase):
    """A synthetic bundle with short chains, end to end."""

    def setUp(self):
        saved = (M.GFX_ROUNDS, M.PTX_ROUNDS, M.REQUIRED_HASHES, M.RESEARCH)
        self.addCleanup(lambda: (setattr(M, "GFX_ROUNDS", saved[0]),
                                 setattr(M, "PTX_ROUNDS", saved[1]),
                                 setattr(M, "REQUIRED_HASHES", saved[2]),
                                 setattr(M, "RESEARCH", saved[3])))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        M.GFX_ROUNDS, M.PTX_ROUNDS, M.RESEARCH = 3, 5, tmp
        M.REQUIRED_HASHES = ("host",)
        self.dir = tmp / "job"
        self.out = self.dir / "out"
        self.out.mkdir(parents=True)
        self.write_bundle()

    def words(self, seed, rounds):
        x = [(seed + i) & 0xFFFFFFFF for i in range(256)]
        for _ in range(rounds):
            x = [((v ^ (v >> 16)) * 1664525 + 1013904223) & 0xFFFFFFFF for v in x]
        return [v ^ i for i, v in enumerate(x)]

    def process(self, name, schedule):
        probe = name == "probe"
        lines = [M.E.HEADER]
        for row in schedule:
            gfx, ptx = M.E.active_sides(row["arm"])
            ready = 1000000 if not row["shared"] or row["arm"] == "gfx" else 800000
            words = ((self.words(row["seed"] ^ 0x80000000, row["gfx_rounds"]) if gfx else [])
                     + (self.words(row["seed"], row["ptx_rounds"]) if ptx else []))
            fields = list(M.request(row)) + [
                ready, 10 if row["arm"].startswith("dual") else 0, ready,
                65536 * gfx, 262144 * ptx, ":".join(map(str, words))]
            lines.append(",".join(map(str, fields)))
        log = [",".join(M.LOG_FIELDS) + ",sent_ns,received_ns"]
        for i, row in enumerate(schedule):
            fields = ["" if row[n] is None else str(row[n]) for n in M.LOG_FIELDS]
            log.append(",".join(fields + [str(2 * i), str(2 * i + 1)]))
        module = "probe.ptx" if probe else "wide.ptx"
        stderr = ["host: uuid_match=1", "host: cuda_cc=8.0 vk_compute_code=8.2",
                  'host: device="GPU" api=1.4.0 driver=7 loader=1.4.0',
                  "host: cuda_shared_per_block=49152",
                  "host: queue_family index=0 flags=0xf count=16",
                  "host: queue_family index=2 flags=0xe count=8",
                  "host: chosen gfx_family=0 gfx_index=0 ptx_family=2 ptx_index=0 priority=1.0",
                  f"host: backend=embedded launch=VK_NV_cuda_kernel_launch module={module} "
                  "function=chain output=host_coherent wait=fence",
                  "host: wrong_seed_rejected side=ptx"]
        stderr += [] if probe else ["host: wrong_seed_rejected side=gfx"]
        clocks = {"exit": 0, "output": "a,b,c,d,e,f,g,h,mig\n1,2,3,4,5,6,7,8,Disabled"}
        record = {"name": name, "exit": 0, "argv": ["./probe" if probe else "./host"],
                  "rows": len(schedule), "clocks_before": clocks, "clocks_after": clocks}
        for suffix, content in (("csv", lines), ("stderr", stderr), ("log.csv", log)):
            data = ("\n".join(content) + "\n").encode()
            (self.out / f"{name}.{suffix}").write_bytes(data)
            record[suffix + "_sha256"] = hashlib.sha256(data).hexdigest()
        return record

    def write_bundle(self):
        plan = M.plan("A")
        records = [self.process(f"restart{e['restart']}", e["rows"]) for e in plan["restarts"]]
        probe = plan["probe"]["rows"]
        records.append(self.process("probe", probe))
        blocks = [M.PROBE_HEADER]
        for trial, row in enumerate(probe):
            depth = 3 if row["shared"] == M.PRIMARY else 5
            blocks += [f"{trial},{b},{row['shared']},{b % 100},{b % 100},"
                       f"{1000 * (b // 100 // depth) + 1},{1000 * (b // 100 // depth) + 9}"
                       for b in range(M.BLOCKS)]
        data = ("\n".join(blocks) + "\n").encode()
        (self.out / "probe.blocks.csv").write_bytes(data)
        records[-1]["blocks.csv_sha256"] = hashlib.sha256(data).hexdigest()
        self.put("status.json", {"study": "e10", "job": "A", "complete": True, "error": None,
                                 "probe": {"complete": True, "error": None},
                                 "processes": records})
        self.put("schedule.json", plan)
        digest = hashlib.sha256((self.out / "schedule.json").read_bytes()).hexdigest()
        zero = "0" * 64
        self.put("provenance.json", {
            "study": "e10", "job": "A", "schedule_sha256": digest,
            "sha256": {n: zero for n in ("host", "wide.ptx", "host.gen.cpp") + M.PROBE_HASHES},
            "protocol": {"restarts": 4, "cycles": 10, "warmup_cycles": 2, "conditioning_rows": 24,
                         "contrasts": [24576, 40960, 49152], "probe_cycles": 4,
                         "probe_doses": [0, 49152, 24576, 40960], "width": 256, "blocks": 1024,
                         "gfx_rounds": M.GFX_ROUNDS, "ptx_rounds": M.PTX_ROUNDS,
                         "path": "deferred"}})
        (self.dir / "build.sha256").write_text(
            "".join(f"{zero}  {n}\n" for n in ("host", "wide.ptx", "host.gen.cpp")))
        sources = M.RESEARCH / "dose"
        sources.mkdir()
        for name in ("probe.cu", "probe.hpp"):
            (sources / name).write_text("")
        empty = hashlib.sha256(b"").hexdigest()
        path = self.out / "provenance.json"
        provenance = json.loads(path.read_text())
        provenance["sha256"].update({"probe.cu": empty, "probe.hpp": empty})
        path.write_text(json.dumps(provenance))
        (self.dir / "manifest.sha256").write_text(
            f"{empty}  dose/probe.cu\n{empty}  dose/probe.hpp\n")

    def put(self, name, data):
        (self.out / name).write_text(json.dumps(data))

    def test_clean_then_wrong_output(self):
        result = M.analyze_job(self.dir, "A")
        self.assertEqual(result["global_problems"], [])
        self.assertEqual(result["label"], "Material")
        self.assertEqual(result["probe"]["problems"], [])
        self.assertTrue(result["probe"]["valid"])

        path = self.out / "restart2.csv"
        lines = path.read_text().splitlines()
        head, word = lines[30].rsplit(":", 1)
        lines[30] = f"{head}:{int(word) ^ 1}"
        path.write_text("\n".join(lines) + "\n")
        status = json.loads((self.out / "status.json").read_text())
        status["processes"][2]["csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.put("status.json", status)
        result = M.analyze_job(self.dir, "A")
        self.assertEqual(result["label"], "Inconclusive")
        self.assertEqual(len(result["global_problems"]), 1, result["global_problems"])

    def test_probe_hash_mismatch_leaves_timing_valid(self):
        path = self.out / "provenance.json"
        provenance = json.loads(path.read_text())
        provenance["sha256"]["probe.cu"] = "1" * 64
        path.write_text(json.dumps(provenance))
        result = M.analyze_job(self.dir, "A")
        self.assertEqual(result["global_problems"], [])
        self.assertEqual(result["label"], "Material")
        self.assertFalse(result["probe"]["valid"])


if __name__ == "__main__":
    unittest.main()
