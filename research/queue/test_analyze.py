"""GPU-free tests for run.py and analyze.py. Run: python3 -m unittest test_analyze"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import analyze as A

HERE = Path(__file__).resolve().parent
MS = 1000000


def cal_time(gr, pr, arm):
    """Solo time model: 4096 rounds take 10 ms."""
    return (gr if arm == "gfx" else pr) * 10 * MS // 4096


def good_time(restart, block, arm):
    return {"gfx": (10 * MS, 0), "ptx": (10 * MS, 0), "gp": (20 * MS, 0), "pg": (20 * MS, 0),
            "dual_gp": (12 * MS, 1000), "dual_pg": (12 * MS, 1000)}[arm]


WORDS = {}


def rows_csv(rows):
    """rows: [(block, arm, seed, gr, pr, elapsed, skew)] -> CSV text with correct outputs."""
    keys = [(r[1], r[2], r[3], r[4]) for r in rows]
    missing = [k for k in keys if k not in WORDS]
    WORDS.update(zip(missing, A.expected_words(missing)))
    lines = [A.HEADER]
    for r, key in zip(rows, keys):
        g, p = A.CHECKED[r[1]]
        lines.append("%d,%s,%d,%d,%d,%d,%d,%d,%d," % (r + (g, p))
                     + ":".join(map(str, WORDS[key])))
    return "\n".join(lines) + "\n"


def make(out, timing=good_time):
    """Write a complete synthetic run."""
    rows = []
    gen = A.pilot_protocol()
    req = next(gen)
    while True:
        block, arm, seed, gr, pr = req
        elapsed = cal_time(gr, pr, arm)
        rows.append(req + (elapsed, 0))
        try:
            req = gen.send(elapsed)
        except StopIteration as stop:
            gr, pr = stop.value
            break
    (out / "pilot.csv").write_text(rows_csv(rows))
    for r in range(A.RESTARTS):
        rows = [(block, arm, seed, gr, pr) + timing(r, block, arm)
                for block, arm, seed in A.restart_schedule(r)]
        (out / ("restart%d.csv" % r)).write_text(rows_csv(rows))
    hashes = {"host": "h"}
    (out / "lock.json").write_text(json.dumps({"gfx_rounds": gr, "ptx_rounds": pr, "sha256": hashes}))
    (out / "provenance.json").write_text(json.dumps({"sha256": hashes}))
    names = ["pilot"] + ["restart%d" % r for r in range(A.RESTARTS)]
    (out / "status.json").write_text(json.dumps(
        {"complete": True, "error": None, "processes": [{"name": n, "exit": 0} for n in names]}))


class Tmp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)


class Protocol(unittest.TestCase):
    def test_splitmix64_reference_vector(self):
        rng = A.SplitMix64(1234567)
        self.assertEqual([rng.next() for _ in range(3)],
                         [6457827717110365317, 3203168211198807973, 9817491932198370423])

    def test_oracle_matches_the_recurrence_with_cross_wiring_seeds(self):
        def chain(x, n):
            for _ in range(n):
                x ^= x >> 16
                x = (x * 1664525 + 1013904223) % 2 ** 32
            return x
        seed = 0xfffffff0  # lanes wrap past 2**32
        words = A.expected_words([("dual_gp", seed, 7, 9), ("gfx", seed, 1, 9)])
        self.assertEqual(words[0], [chain(seed ^ 0x80000000, 7)]
                         + [chain((seed + i) % 2 ** 32, 9) for i in range(32)])
        self.assertEqual(words[1], [chain(0x7ffffff0, 1)])
        # more lanes than one oracle batch, across two round counts
        many = A.expected_words([("ptx", s, 1, n) for n in (3, 4) for s in (100, 200, 300)])
        self.assertEqual(many, [[chain(s + i, n) for i in range(32)]
                                for n in (3, 4) for s in (100, 200, 300)])

    def test_schedule_is_balanced_per_block_and_varies(self):
        rows = A.restart_schedule(0)
        self.assertEqual(len(rows), 72)
        orders = set()
        for b in range(12):
            chunk = rows[6 * b:6 * b + 6]
            self.assertEqual({r[0] for r in chunk}, {b})
            self.assertEqual(sorted(r[1] for r in chunk), sorted(A.ARMS))
            orders.add(tuple(r[1] for r in chunk))
        self.assertGreater(len(orders), 1)
        self.assertEqual(len({r[2] for r in rows}), 72)
        self.assertNotEqual(rows, A.restart_schedule(1))

    def calibrate(self, model):
        gen = A.pilot_protocol()
        req = next(gen)
        while True:
            try:
                req = gen.send(model(req))
            except StopIteration as stop:
                return stop.value

    def test_calibration_window_edges_are_inclusive(self):
        for edge in (8 * MS, 16 * MS):
            self.assertEqual(self.calibrate(lambda req: edge), (16, 16))

    def test_calibration_uses_median_after_two_warmups(self):
        seen = {}

        def model(req):
            n = seen[req[:2]] = seen.get(req[:2], 0) + 1
            return 100 * MS if n in (1, 2, 3, 4) else 10 * MS
        # 100 ms warm-ups and two slow measured runs leave a 10 ms median
        self.assertEqual(self.calibrate(model), (16, 16))

    def test_calibration_skip_and_cap_stop(self):
        with self.assertRaisesRegex(A.CalibrationError, "skipped"):
            self.calibrate(lambda req: 17 * MS)
        with self.assertRaisesRegex(A.CalibrationError, "cap"):
            self.calibrate(lambda req: 1 * MS)


class Verdict(Tmp):
    def run_with(self, override=None):
        """override: {arm: (elapsed, skew)} applied where select(restart, block) is true."""
        make(self.dir, override or good_time)
        return A.analyze(self.dir)

    def uniform(self, restarts=range(5), **arms):
        def timing(r, b, arm):
            if r in restarts and arm in arms:
                v = arms[arm]
                return v if isinstance(v, tuple) else (v, 1000 if arm.startswith("dual") else 0)
            return good_time(r, b, arm)
        return self.run_with(timing)

    def test_candidate(self):
        result = self.run_with()
        self.assertEqual(result["verdict"], "Candidate compression", result["reasons"])
        self.assertEqual(result["restarts"][0]["medians_ns"]["dual_gp"], 12 * MS)

    def test_compression_boundary_is_inclusive(self):
        self.assertEqual(self.uniform(dual_gp=16 * MS)["verdict"], "Candidate compression")
        self.assertEqual(self.uniform(dual_gp=16 * MS + 1)["verdict"], "Criterion not met")

    def test_each_of_both_inequalities_is_required(self):
        # S > sum: D <= 0.8 S but not 0.8 sum
        self.assertEqual(self.uniform(gp=22 * MS, pg=22 * MS, dual_gp=17 * MS)["verdict"],
                         "Criterion not met")
        # S < sum: D <= 0.8 sum but not 0.8 S
        self.assertEqual(self.uniform(gp=18 * MS, dual_gp=15 * MS)["verdict"], "Criterion not met")

    def test_mixed_when_only_some_restarts_meet(self):
        self.assertEqual(self.uniform(restarts=[3], dual_pg=19 * MS)["verdict"], "Mixed")

    def test_validity_edges(self):
        cases = [
            ({"gfx": 5 * MS, "ptx": 10 * MS, "gp": 15 * MS, "pg": 15 * MS}, True),
            ({"gfx": 5 * MS - 1, "ptx": 9 * MS, "gp": 14 * MS, "pg": 14 * MS}, False),
            ({"gfx": 25 * MS, "ptx": 25 * MS, "gp": 50 * MS, "pg": 50 * MS}, True),
            ({"gfx": 25 * MS + 1, "ptx": 25 * MS, "gp": 50 * MS, "pg": 50 * MS}, False),
            ({"gfx": 20 * MS + 1, "ptx": 10 * MS, "gp": 30 * MS, "pg": 30 * MS}, False),
            ({"gp": 22 * MS, "pg": 18 * MS}, True),
            ({"gp": 22 * MS + 1}, False),
            ({"pg": 18 * MS - 1}, False),
        ]
        for arms, valid in cases:
            with self.subTest(arms=arms):
                self.assertEqual(self.uniform(restarts=[2], **arms)["verdict"] != "Inconclusive", valid)

    def test_skew_limit_is_strict_and_applies_to_every_measured_dual_trial(self):
        for block, skew, valid in ((7, MS - 1, True), (7, MS, False), (1, 5 * MS, True)):
            with self.subTest(block=block, skew=skew):
                def timing(r, b, arm):
                    if (r, b, arm) == (4, block, "dual_pg"):
                        return 12 * MS, skew
                    return good_time(r, b, arm)
                self.assertEqual(self.run_with(timing)["verdict"] != "Inconclusive", valid)

    def test_warmup_blocks_do_not_enter_medians(self):
        def timing(r, b, arm):
            return (500 * MS, 0) if b < 2 else good_time(r, b, arm)
        self.assertEqual(self.run_with(timing)["verdict"], "Candidate compression")


class InvalidData(Tmp):
    def tamper(self, name, fn):
        make(self.dir)
        path = self.dir / name
        lines = path.read_text().splitlines()
        fn(lines)
        path.write_text("\n".join(lines) + "\n")
        result = A.analyze(self.dir)
        self.assertEqual(result["verdict"], "Inconclusive")
        self.assertTrue(result["reasons"])

    def field(self, index, column, value):
        def fn(lines):
            f = lines[index].split(",")
            f[column] = value(f[column])
            lines[index] = ",".join(f)
        return fn

    def test_bad_rows(self):
        bump = lambda v: str(int(v) + 1)
        for label, name, fn in [
            ("header", "restart0.csv", lambda l: l.__setitem__(0, l[0] + ",x")),
            ("truncated", "restart4.csv", lambda l: l.pop()),
            ("extra", "restart1.csv", lambda l: l.append(l[-1])),
            ("reordered", "restart1.csv", lambda l: l.insert(1, l.pop(2))),
            ("seed", "restart2.csv", self.field(5, 2, bump)),
            ("rounds", "restart2.csv", self.field(5, 3, bump)),
            ("elapsed", "restart2.csv", self.field(5, 5, lambda v: "nan")),
            ("zero elapsed", "restart2.csv", self.field(5, 5, lambda v: "0")),
            ("checked", "restart3.csv", self.field(1, 8, bump)),
            ("output word", "restart3.csv",
             self.field(1, 9, lambda v: ":".join([str(int(v.split(":")[0]) ^ 1)] + v.split(":")[1:]))),
            ("missing word", "restart3.csv", self.field(1, 9, lambda v: v + ":0")),
            ("fields", "restart3.csv", lambda l: l.__setitem__(1, "0,gfx")),
            ("pilot seed", "pilot.csv", self.field(1, 2, bump)),
            ("pilot missing row", "pilot.csv", lambda l: l.pop()),
            ("pilot extra row", "pilot.csv", lambda l: l.append(l[-1])),
        ]:
            with self.subTest(label):
                self.tamper(name, fn)

    def test_missing_or_inconsistent_files(self):
        def edit(name, **changes):
            data = json.loads((self.dir / name).read_text())
            data.update(changes)
            (self.dir / name).write_text(json.dumps(data))
        for label, breakage in [
            ("no pilot", lambda: (self.dir / "pilot.csv").unlink()),
            ("no restart", lambda: (self.dir / "restart4.csv").unlink()),
            ("no status", lambda: (self.dir / "status.json").unlink()),
            ("bad lock json", lambda: (self.dir / "lock.json").write_text("{")),
            ("wrong lock", lambda: edit("lock.json", gfx_rounds=1)),
            ("changed binary", lambda: edit("provenance.json", sha256={"host": "other"})),
            ("incomplete", lambda: edit("status.json", complete=False, error="timeout")),
            ("nonzero exit", lambda: edit("status.json", processes=[{"name": "pilot", "exit": 3}])),
        ]:
            with self.subTest(label):
                make(self.dir)
                breakage()
                self.assertEqual(A.analyze(self.dir)["verdict"], "Inconclusive")


FAKE_HOST = r'''#!{python}
import os, sys
sys.path.insert(0, {here!r})
import analyze as A
gr, pr = sys.argv[1:3]
print(A.HEADER, flush=True)
fail = os.environ.get("FAIL_ARGV") == gr + " " + pr
for n, line in enumerate(sys.stdin):
    f = line.split()
    block, arm, seed = f[:3]
    g, p = f[3:] if len(f) == 5 else (gr, pr)
    cg, cp = A.CHECKED[arm]
    words = ":".join(map(str, A.expected_words([(arm, int(seed), int(g), int(p))])[0]))
    solo = (int(g) if arm == "gfx" else int(p)) * 10000000 // 4096
    elapsed = {{"gfx": solo, "ptx": solo, "gp": 20000000, "pg": 20000000}}.get(arm, 12000000)
    bad = fail and n == 9
    print(",".join(map(str, (block, arm, seed, g, p, elapsed, 1000 if arm.startswith("dual") else 0,
                             0 if bad else cg, cp, words))), flush=True)
    if bad:
        sys.exit(3)
'''


UUID = "GPU-01234567-89ab-cdef-0123-456789abcdef"


class Runner(Tmp):
    def setUp(self):
        super().setUp()
        self.fake("host", FAKE_HOST.format(python=sys.executable, here=str(HERE)))
        self.fake("nvidia-smi", "#!/bin/sh\necho 'clocks.sm, mig.mode.current'\necho '210 MHz, Disabled'\n")

    def fake(self, name, text):
        path = self.dir / name
        path.write_text(text)
        path.chmod(0o755)

    def run_cli(self, **env):
        env = dict(os.environ, PATH=str(self.dir) + os.pathsep + os.environ["PATH"],
                   **dict({"CUDA_VISIBLE_DEVICES": UUID}, **env))
        return subprocess.run([sys.executable, str(HERE / "run.py"), "out"], cwd=self.dir, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              timeout=60)

    def test_full_run_is_accepted_by_analyze(self):
        done = self.run_cli()
        self.assertEqual(done.returncode, 0, done.stderr)
        result = A.analyze(self.dir / "out")
        self.assertEqual(result["verdict"], "Candidate compression", result["reasons"])

    def test_failure_preserves_partial_rows_and_stops(self):
        done = self.run_cli(FAIL_ARGV="4096 4096")
        self.assertNotEqual(done.returncode, 0)
        out = self.dir / "out"
        self.assertEqual(len((out / "restart0.csv").read_text().splitlines()), 11)
        self.assertFalse((out / "restart1.csv").exists())
        status = json.loads((out / "status.json").read_text())
        self.assertEqual(status["processes"][-1]["exit"], 3)
        self.assertFalse(status["complete"])
        self.assertEqual(A.analyze(out)["verdict"], "Inconclusive")

    def test_only_the_assigned_gpu_is_queried_and_no_identifiers_are_recorded(self):
        self.fake("nvidia-smi", "#!/bin/sh\ncase \"$*\" in *'-i %s') m=Disabled;; *) m=Enabled;; "
                  "esac\necho 'mig.mode.current'\necho $m\n" % UUID)
        done = self.run_cli(PRIVATE_NOTE="x", CUDA_HOME="/private/cuda")
        self.assertEqual(done.returncode, 0, done.stderr)
        out = self.dir / "out"
        self.assertTrue((out / "restart4.stderr").is_file())
        for path in out.iterdir():
            for secret in (UUID, "/private/cuda", str(self.dir), os.uname().nodename):
                self.assertNotIn(secret, path.read_text(), path.name)

    def test_anything_but_one_full_uuid_is_rejected_without_a_query(self):
        self.fake("nvidia-smi", "#!/bin/sh\ntouch queried\necho 'mig.mode.current'\necho Disabled\n")
        for value in ("", "0", "0,1", UUID + "," + UUID, "GPU-0123", "MIG-" + UUID[4:]):
            with self.subTest(value=value):
                shutil.rmtree(self.dir / "out", ignore_errors=True)
                self.assertNotEqual(self.run_cli(CUDA_VISIBLE_DEVICES=value).returncode, 0)
                self.assertFalse((self.dir / "queried").exists())
                self.assertFalse((self.dir / "out" / "pilot.csv").exists())

    def test_tool_error_text_is_not_recorded(self):
        self.fake("nvidia-smi", "#!/bin/sh\necho private-detail\necho private-detail >&2\nexit 9\n")
        done = self.run_cli()
        self.assertNotEqual(done.returncode, 0)
        recorded = done.stdout + done.stderr + "".join(
            p.read_text() for p in (self.dir / "out").iterdir())
        self.assertNotIn("private-detail", recorded)

    def test_refuses_to_overwrite(self):
        (self.dir / "out").mkdir()
        (self.dir / "out" / "pilot.csv").write_text("keep")
        self.assertNotEqual(self.run_cli().returncode, 0)
        self.assertEqual((self.dir / "out" / "pilot.csv").read_text(), "keep")

    def test_mig_enabled_stops_before_any_trial(self):
        self.fake("nvidia-smi", "#!/bin/sh\necho 'mig.mode.current'\necho 'Enabled'\n")
        self.assertNotEqual(self.run_cli().returncode, 0)
        self.assertFalse((self.dir / "out" / "pilot.csv").exists())


if __name__ == "__main__":
    unittest.main()
