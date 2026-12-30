"""Synthetic E10 collections for analyze.py; no GPU. From research/dose/:
python3 -B -m unittest test_analyze"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
import analyze as S

D = S.D
SOLO = 3000000
SNAPSHOT = {"exit": 0, "output": "header\nt,gpu,1,P0,1,1,1,1,Disabled"}
# resident blocks per SM the synthetic probe shows at each dose
DEPTH = {0: 6, 24576: 4, 40960: 3, 49152: 2}


def log_lines(module):
    """As the producers log it: the ptx-only probe never runs, so never rejects, gfx."""
    sides = ("ptx",) if module == "probe.ptx" else ("gfx", "ptx")
    return ["host: uuid_match=1", "host: cuda_shared_per_block=49152",
            "host: chosen gfx_family=0 gfx_index=0 ptx_family=2 ptx_index=0 priority=1.0",
            S.S.BACKEND.replace("wide.ptx", module)] + [
        "host: wrong_seed_rejected side=%s" % side for side in sides]


def timing(spec):
    """Solo 3 ms, serial 6 ms, dual 4.5 ms; dose 49152 takes 0.8 of it except gfx solo and
    the serial and ptx comparators, which do not move."""
    arm = spec["arm"]
    elapsed = SOLO if arm in S.S.SIDES else 2 * SOLO if arm in S.S.SERIALS else 3 * SOLO // 2
    if spec["shared"] == D.PRIMARY and arm in S.DUALS:
        elapsed = elapsed * 4 // 5
    return {"elapsed": elapsed, "ready": elapsed, "skew": 1000 if arm in S.DUALS else 0}


def scale(row, num, den=10):
    row["elapsed"] = row["ready"] = row["ready"] * num // den


def blocks_csv(schedule, edit=None):
    """Each SM holds DEPTH[dose] blocks at a time, in back-to-back generations."""
    lines = [S.BLOCKS_HEADER]
    for spec in schedule:
        depth = DEPTH[spec["shared"]]
        for block in range(D.BLOCKS):
            sm, slot = block % 100, block // 100
            record = {"trial": spec["index"], "block": block, "bytes": spec["shared"], "sm0": sm,
                      "sm1": sm, "t0": 1000 + 10 * (slot // depth),
                      "t1": 1010 + 10 * (slot // depth)}
            if edit:
                edit(record)
            lines.append(",".join(str(record[n]) for n in S.BLOCKS_HEADER.split(",")))
    return lines


def collect(out, job="A", edit=None, edit_rows=None, edit_blocks=None, probe_error=None):
    """Write a complete collection. edit(restart, spec, row) may change a row's timing."""
    plan = D.schedule(job)
    processes = []
    names = [(n, plan["restarts"][r]["rows"], "./host", "wide.ptx", r)
             for r, n in enumerate(S.PROCESSES)]
    names.append(("probe", plan["probe"]["rows"], "./probe", "probe.ptx", None))
    for name, schedule, binary, module, restart in names:
        lines, log, clock = [S.P.HEADER], [D.LOG_HEADER], 0
        for spec in schedule:
            row = timing(spec)
            if edit and restart is not None:
                edit(restart, spec, row)
            gfx, ptx = (n > 0 for n in S.P.A.CHECKED[spec["arm"]])
            lines.append(",".join(map(str, D.request(spec) + (
                row["elapsed"], row["skew"], row["ready"], D.WIDTH ** 2 * gfx,
                D.BLOCKS * 256 * ptx, ":".join(["0"] * (S.P.WORDS * (gfx + ptx)))))))
            log.append(",".join(["" if spec[n] is None else str(spec[n]) for n in D.LOG_FIELDS]
                                + [str(clock + 1), str(clock + 2)]))
            clock += 2
        if edit_rows:
            edit_rows(name, lines)
        files = {"csv": lines, "stderr": log_lines(module), "log.csv": log}
        if name == "probe":
            files["blocks.csv"] = blocks_csv(schedule, edit_blocks)
        record = {"name": name, "argv": [binary], "exit": 0, "rows": len(lines) - 1,
                  "clocks_before": SNAPSHOT, "clocks_after": SNAPSHOT}
        for suffix, text in files.items():
            data = ("\n".join(text) + "\n").encode()
            (out / (name + "." + suffix)).write_bytes(data)
            record[suffix + "_sha256"] = hashlib.sha256(data).hexdigest()
        processes.append(record)
    data = json.dumps(plan).encode()
    (out / "schedule.json").write_bytes(data)
    (out / "provenance.json").write_text(json.dumps({
        "study": "e10", "job": job, "job_index": D.JOBS[job],
        "sha256": {n: "0" * 64 for n in S.HASHES + S.PROBE_HASHES},
        "schedule_sha256": hashlib.sha256(data).hexdigest()}))
    (out / "status.json").write_text(json.dumps({
        "study": "e10", "job": job, "complete": True, "error": None,
        "probe": {"complete": probe_error is None, "error": probe_error},
        "processes": processes}))


def primary(spec, contrast=49152):
    return spec["phase"] == "measured" and spec["contrast"] == contrast


def dosed_dual(spec):
    return primary(spec) and spec["shared"] == D.PRIMARY and spec["arm"] in S.DUALS


class Synthetic(unittest.TestCase):
    """Output words are not replayed (replay.cpp is covered by ../pressure)."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        patch = mock.patch.object(S.S, "verify", lambda requests: [True] * len(requests))
        patch.start()
        self.addCleanup(patch.stop)

    def analyze(self, **kwargs):
        collect(self.out, **kwargs)
        return S.analyze(self.out)


class Schedule(unittest.TestCase):
    def test_each_arm_and_contrast_is_balanced_with_one_seed_per_pair(self):
        for job in D.JOBS:
            for entry in D.schedule(job)["restarts"]:
                rows = [r for r in entry["rows"] if r["phase"] == "measured"]
                self.assertEqual(len(rows), 8 * 18 * 2)
                for first, second in zip(rows[::2], rows[1::2]):
                    self.assertEqual((first["seed"], first["arm"]),
                                     (second["seed"], second["arm"]))
                    self.assertEqual({first["shared"], second["shared"]},
                                     {0, first["contrast"]})
                    self.assertEqual(first["shared"] != 0, first["order"] == "treatment_first")
                for contrast in D.CONTRASTS:
                    for arm in S.P.A.ARMS:
                        orders = [r["order"] for r in rows[::2]
                                  if (r["contrast"], r["arm"]) == (contrast, arm)]
                        self.assertEqual(sorted(orders), ["control_first"] * 4
                                         + ["treatment_first"] * 4)


class Verdicts(Synthetic):
    def test_material_dual_specific_and_probe_supported(self):
        result = self.analyze(job="B")
        self.assertEqual((result["reasons"], result["verdict"], result["dual_specific"]),
                         ([], S.MATERIAL, True))
        self.assertEqual({r["primary"] for r in result["restarts"]}, {0.8})
        self.assertEqual(len(result["cells"]), 4 * 3 * 6)
        self.assertEqual(result["probe"]["status"], S.SUPPORTED)

    def test_exactly_ten_percent_is_material_and_less_is_not(self):
        for ready, expected in ((4050000, S.MATERIAL), (4050001, S.NOT_MATERIAL)):
            with self.subTest(ready=ready):
                def edit(restart, spec, row):
                    if dosed_dual(spec):
                        row["elapsed"] = row["ready"] = ready

                with tempfile.TemporaryDirectory() as temp:
                    collect(Path(temp), edit=edit)
                    self.assertEqual(S.analyze(temp)["verdict"], expected)

    def test_worse_dual_order_decides_and_one_restart_makes_it_mixed(self):
        def edit(restart, spec, row):
            if restart == 2 and dosed_dual(spec) and spec["arm"] == "dual_pg":
                row["elapsed"] = row["ready"] = 4400000

        self.assertEqual(self.analyze(edit=edit)["verdict"], S.MIXED)

    def test_standalone_speedup_is_not_dual_specific(self):
        def edit(restart, spec, row):
            if spec["shared"] == D.PRIMARY and spec["arm"] == "ptx":
                scale(row, 8)

        result = self.analyze(edit=edit)
        self.assertEqual((result["verdict"], result["dual_specific"]), (S.MATERIAL, False))

    def test_carryover_between_treatment_orders_is_inconclusive(self):
        def edit(restart, spec, row):
            if restart == 1 and dosed_dual(spec) and spec["order"] == "control_first":
                row["elapsed"] = row["ready"] = 4200000  # 0.93 against 0.80

        result = self.analyze(edit=edit)
        self.assertEqual((result["verdict"], result["dual_specific"]), (S.INCONCLUSIVE, None))
        self.assertIn("dual_gp treatment order effect above 0.10",
                      result["restarts"][1]["failures"])

    def test_moving_graphics_placebo_is_inconclusive(self):
        def edit(restart, spec, row):
            if restart == 3 and primary(spec) and spec["arm"] == "gfx" and spec["shared"]:
                scale(row, 8)

        self.assertEqual(self.analyze(edit=edit)["verdict"], S.INCONCLUSIVE)

    def test_two_skewed_rows_of_eight_are_inconclusive_and_one_is_not(self):
        for bad, expected in ((1, S.MATERIAL), (2, S.INCONCLUSIVE)):
            with self.subTest(bad=bad):
                def edit(restart, spec, row):
                    if (restart == 0 and dosed_dual(spec) and spec["arm"] == "dual_gp"
                            and spec["cycle"] < D.WARMUP_CYCLES + bad):
                        row["skew"] = SOLO // 10

                with tempfile.TemporaryDirectory() as temp:
                    collect(Path(temp), edit=edit)
                    self.assertEqual(S.analyze(temp)["verdict"], expected)


class Invalid(Synthetic):
    def test_missing_pair_is_inconclusive(self):
        def edit_rows(name, lines):
            if name == "restart0":
                del lines[-2:]

        result = self.analyze(edit_rows=edit_rows)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertIn("restart0: 382 rows, expected 384", result["reasons"])

    def test_wrong_output_is_inconclusive(self):
        with mock.patch.object(S.S, "verify", lambda requests: [False] * len(requests)):
            result = self.analyze()
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertIn("differ from the replay", result["reasons"][-1])
        self.assertEqual(result["probe"]["status"], S.UNKNOWN)


class Probe(Synthetic):
    def test_touching_intervals_do_not_overlap(self):
        self.assertEqual(S.max_depth([(0, 5), (5, 9)]), 1)
        self.assertEqual(S.max_depth([(0, 6), (5, 9), (5, 7)]), 3)

    def test_probe_problems_never_change_the_primary_verdict(self):
        def allocation(record):
            if record["trial"] == 1 and record["block"] == 0:
                record["bytes"] += 1

        def migration(record):
            if record["block"] == 7:
                record["sm1"] += 1

        def narrow(record):  # 89 SMs
            record["sm0"] = record["sm1"] = record["sm0"] % 89

        def shallow(record):  # one block at a time everywhere: control depth 1
            record["t0"] = 1000 + 10 * record["block"]
            record["t1"] = record["t0"] + 10

        for kwargs, expected in (({"edit_blocks": allocation}, S.UNKNOWN),
                                 ({"edit_blocks": migration}, S.UNKNOWN),
                                 ({"probe_error": "host exit status 2"}, S.UNKNOWN),
                                 ({"edit_blocks": narrow}, S.UNKNOWN),
                                 ({"edit_blocks": shallow}, S.UNSUPPORTED)):
            with self.subTest(expected=expected, kwargs=sorted(kwargs)):
                with tempfile.TemporaryDirectory() as temp:
                    collect(Path(temp), **kwargs)
                    result = S.analyze(temp)
                self.assertEqual((result["verdict"], result["probe"]["status"]),
                                 (S.MATERIAL, expected))


class Combined(Synthetic):
    def job(self, name, **kwargs):
        out = self.out / name
        out.mkdir(exist_ok=True)
        collect(out, job=name, **kwargs)
        return S.analyze(out)

    def test_jobs_combine_only_as_a_and_b_of_one_build_and_gpu(self):
        a, b = self.job("A"), self.job("B")
        both = S.combine(a, b)
        self.assertEqual((both["verdict"], both["dual_specific"], both["probe"]),
                         (S.MATERIAL, True, S.SUPPORTED))
        other_build = dict(b, identity=dict(b["identity"],
                                            sha256=dict(b["identity"]["sha256"], host="1" * 64)))
        other_gpu = dict(b, identity=dict(b["identity"], gpu=[["other", "1"]]))
        for first, second in ((a, a), (b, a), (a, other_build), (a, other_gpu)):
            result = S.combine(first, second)
            self.assertEqual((result["verdict"], result["dual_specific"], result["probe"]),
                             (S.INCONCLUSIVE, None, S.UNKNOWN))
            self.assertTrue(result["reasons"])

    def test_diagnostic_hashes_veto_the_probe_but_never_the_timing(self):
        a = self.job("A")
        self.job("B")
        path = self.out / "B" / "provenance.json"
        original = json.loads(path.read_text())
        for name in ("probe", "probe.ptx", "probe.cu"):
            for value in ("1" * 64, "malformed", None):
                with self.subTest(name=name, value=value):
                    changed = dict(original, sha256=dict(original["sha256"], **{name: value}))
                    if value is None:
                        del changed["sha256"][name]
                    path.write_text(json.dumps(changed))
                    b = S.analyze(self.out / "B")
                    self.assertEqual((b["verdict"], b["reasons"]), (S.MATERIAL, []))
                    self.assertEqual(b["probe"]["status"],
                                     S.SUPPORTED if value == "1" * 64 else S.UNKNOWN)
                    both = S.combine(a, b)
                    self.assertEqual((both["verdict"], both["dual_specific"], both["probe"]),
                                     (S.MATERIAL, True, S.UNKNOWN))
                    self.assertIn(name, both["probe_reasons"][0])

    def test_every_emitted_hash_but_the_probe_only_ones_must_match(self):
        a, b = self.job("A"), self.job("B")
        sha = b["identity"]["sha256"]

        def combined(x, y):
            result = S.combine(dict(a, identity=dict(a["identity"], sha256=x)),
                               dict(b, identity=dict(b["identity"], sha256=y)))
            return result["verdict"], result["probe"]

        extra = dict(sha, **{"job.sh": "0" * 64})  # emitted, but not in HASHES
        changed = dict(extra, **{"job.sh": "1" * 64})
        for x, y in ((extra, changed), (extra, sha), (sha, extra)):
            self.assertEqual(combined(x, y), (S.INCONCLUSIVE, S.UNKNOWN))
        self.assertEqual(combined(extra, extra), (S.MATERIAL, S.SUPPORTED))
        for name in ("probe.cubin", "probe.sass", "probe.build.log"):
            self.assertEqual(combined(sha, dict(sha, **{name: "1" * 64})),
                             (S.MATERIAL, S.UNKNOWN))

    def test_dual_specific_needs_both_jobs_and_a_combined_material(self):
        def fast_ptx(restart, spec, row):
            if restart == 3 and spec["shared"] == D.PRIMARY and spec["arm"] == "ptx":
                scale(row, 8)

        def slow(restart, spec, row):
            if dosed_dual(spec):
                row["elapsed"] = row["ready"] = 4400000

        a = self.job("A")
        for edit, expected in ((fast_ptx, (S.MATERIAL, False)), (slow, (S.MIXED, None))):
            result = S.combine(a, self.job("B", edit=edit))
            self.assertEqual((result["verdict"], result["dual_specific"]), expected)


if __name__ == "__main__":
    unittest.main()
