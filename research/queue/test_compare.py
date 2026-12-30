"""GPU-free tests for compare.py. Run: python3 -m unittest test_compare"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import analyze as A
import compare as C
import run as R

MS = 1000000
SMALL = (16, 16)
TIMES = {"gfx": 10 * MS, "ptx": 10 * MS, "gp": 20 * MS, "pg": 20 * MS,
         "dual_gp": 12 * MS, "dual_pg": 12 * MS}
NATIVE_TIMES = dict(TIMES, dual_gp=20 * MS, dual_pg=20 * MS)
# Shape of run.clocks(): nvidia-smi CSV header plus one row per --query-gpu field.
CLOCKS = {"exit": 0, "output": "header\n2026/01/01 00:00:00.000, A100, 580.95.05, P0, 1410 MHz, "
                               "1593 MHz, 60.00 W, 30, Disabled"}

# Stands in for ./host: same argv, protocol and log lines, pure-Python oracle.
FAKE_HOST = """#!%s
import sys
gr, pr = int(sys.argv[1]), int(sys.argv[2])
native = sys.argv[3:] == ["--native"]
def chain(x, n):
    for _ in range(n):
        x ^= x >> 16
        x = (x * 1664525 + 1013904223) %% 2 ** 32
    return x
backend = ("backend=native context=primary stream_flags=0x1 cuda_driver=12060 module=kernel.ptx "
           "function=chain output=mapped_pinned_host wait=poll" if native else
           "backend=embedded launch=VK_NV_cuda_kernel_launch module=kernel.ptx function=chain "
           "output=host_coherent wait=fence")
for line in ("uuid_match=1", backend, "wrong_seed_rejected side=gfx", "wrong_seed_rejected side=ptx"):
    print("host: " + line, file=sys.stderr)
print(%r, flush=True)
defaults = gr, pr
for line in sys.stdin:
    block, arm, seed, *override = line.split()
    gr, pr = map(int, override) if override else defaults
    seed = int(seed)
    words = []
    g, p = {"gfx": (1, 0), "ptx": (0, 32)}.get(arm, (1, 32))
    if g:
        words.append(chain(seed ^ 0x80000000, gr))
    words += [chain((seed + i) %% 2 ** 32, pr) for i in range(p)]
    ns = (%r if native else %r)[arm]
    print(block, arm, seed, gr, pr, ns, 1000 if arm.startswith("dual") else 0, g, p,
          ":".join(map(str, words)), sep=",", flush=True)
""" % (sys.executable, A.HEADER, NATIVE_TIMES, TIMES)


def patched(host=FAKE_HOST):
    """Temporary build directory as cwd, with a fake host and no GPU tools."""
    build = Path(tempfile.mkdtemp())
    (build / "host").write_text(host)
    (build / "host").chmod(0o755)
    (build / "kernel.ptx").write_text("ptx")
    return build


def run_in(build, out):
    old = os.getcwd()
    os.chdir(build)
    try:
        with mock.patch.object(R, "clocks", return_value=CLOCKS), \
                mock.patch.object(C, "ROUNDS", SMALL):
            C.run(out)
    finally:
        os.chdir(old)


def analyze(out):
    with mock.patch.object(C, "ROUNDS", SMALL):
        return C.analyze(out)


def edit_rows(out, name, change):
    """Apply change(fields) to every row of one CSV and re-record its hash."""
    path = out / (name + ".csv")
    header, *rows = path.read_text().splitlines()
    rows = [f.split(",") for f in rows]
    for fields in rows:
        change(fields)
    path.write_text("\n".join([header] + [",".join(f) for f in rows]) + "\n")
    status = json.loads((out / "status.json").read_text())
    for record in status["processes"]:
        if record["name"] == name:
            record["csv_sha256"] = C.sha256(path)
    (out / "status.json").write_text(json.dumps(status))


def set_times(arms, ns):
    def change(f):
        if f[1] in arms:
            f[5] = str(ns)
    return change


class Collected(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = patched()
        cls.good = cls.build / "out"
        run_in(cls.build, cls.good)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.build)

    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.out)
        shutil.copytree(self.good, self.out, dirs_exist_ok=True)

    def assert_inconclusive(self, text):
        result = analyze(self.out)
        self.assertEqual(result["verdict"], "Inconclusive")
        self.assertTrue(any(text in r for r in result["reasons"]), result["reasons"])

    def test_alternating_order_paired_schedules_and_contrast(self):
        status = json.loads((self.out / "status.json").read_text())
        self.assertEqual([p["name"] for p in status["processes"]][:6],
                         ["embedded/conditioning", "native/conditioning",
                          "embedded/restart0", "native/restart0",
                          "native/restart1", "embedded/restart1"])
        rows = (self.out / "native/conditioning.csv").read_text().splitlines()[1:]
        self.assertEqual([r.split(",")[3] for r in rows], ["16", "1024"] * 4 + ["16"] * 12)
        for r in range(A.RESTARTS):
            seeds = [[line.split(",")[:3] for line in
                      (self.out / b / ("restart%d.csv" % r)).read_text().splitlines()]
                     for b in C.BACKENDS]
            self.assertEqual(seeds[0], seeds[1])
        result = analyze(self.out)
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["verdict"], C.CONTRAST)

    def test_one_compressed_native_pair_is_mixed(self):
        edit_rows(self.out, "native/restart3", set_times(("dual_gp", "dual_pg"), 12 * MS))
        result = analyze(self.out)
        self.assertEqual(result["verdict"], "Mixed")
        self.assertEqual(result["backends"], {"embedded": "compressed", "native": "mixed"})

    def test_one_fast_native_order_is_not_near_serial(self):
        for r in range(A.RESTARTS):
            edit_rows(self.out, "native/restart%d" % r, set_times(("dual_pg",), 18 * MS))
        self.assertEqual(analyze(self.out)["verdict"], "Native intermediate")

    def test_embedded_without_compression_is_not_replicated(self):
        for r in range(A.RESTARTS):
            edit_rows(self.out, "embedded/restart%d" % r,
                      set_times(("dual_gp", "dual_pg"), 20 * MS))
        self.assertEqual(analyze(self.out)["verdict"], "Embedded not replicated")

    def test_conditioning_is_validated_but_its_timing_is_ignored(self):
        edit_rows(self.out, "native/conditioning", set_times(("gfx",), 900 * MS))
        self.assertEqual(analyze(self.out)["verdict"], C.CONTRAST)
        edit_rows(self.out, "native/conditioning", lambda f: f.__setitem__(9, "0"))
        self.assert_inconclusive("wrong")

    def test_cross_backend_solo_drift_is_inconclusive_only_above_ten_percent(self):
        edit_rows(self.out, "native/restart2", set_times(("gfx",), 11 * MS))
        self.assertEqual(analyze(self.out)["reasons"], [])
        edit_rows(self.out, "native/restart2", set_times(("gfx",), 11 * MS + 1))
        self.assert_inconclusive("pair 2: gfx solo medians")

    def test_e03_gate_applies_to_each_backend(self):
        edit_rows(self.out, "native/restart4", set_times(("gp",), 23 * MS))
        self.assert_inconclusive("native/restart4: gp not within 10%")

    def test_wrong_output_word(self):
        def corrupt(f):
            if f[0] == "0" and f[1] == "gfx":  # warm-up rows count too
                f[9] = str(int(f[9]) ^ 1)
        edit_rows(self.out, "native/restart1", corrupt)
        self.assert_inconclusive("wrong output words")

    def test_csv_changed_after_collection(self):
        path = self.out / "native" / "restart0.csv"
        path.write_text(path.read_text().replace(",20000000,", ",19999999,", 1))
        self.assert_inconclusive("csv changed")

    def test_missing_or_malformed_hashes(self):
        path = self.out / "provenance.json"
        good = json.loads(path.read_text())["sha256"]
        for hashes in ({}, {"host": good["host"]}, dict(good, host=""), dict(good, host=None),
                       dict(good, **{"kernel.ptx": "abc"})):
            with self.subTest(hashes=hashes):
                path.write_text(json.dumps({"sha256": hashes}))
                self.assert_inconclusive("provenance.json")

    def test_missing_or_incomplete_clock_snapshot(self):
        path = self.out / "status.json"
        text = path.read_text()
        header, row = CLOCKS["output"].split("\n")
        bad = [None, {}, {"error": "no GPU"}, {"exit": 9}, dict(CLOCKS, output=""),
               dict(CLOCKS, output=header), dict(CLOCKS, output=header + "\n" + row[:row.rindex(",")]),
               dict(CLOCKS, output=header + "\n" + row.replace("P0", ""))]
        for end in ("clocks_before", "clocks_after"):
            for snapshot in bad:
                with self.subTest(end=end, snapshot=snapshot):
                    status = json.loads(text)
                    status["processes"][3][end] = snapshot
                    if snapshot is None:
                        del status["processes"][3][end]
                    path.write_text(json.dumps(status))
                    self.assert_inconclusive("native/restart0")

    def test_processes_out_of_order(self):
        path = self.out / "status.json"
        status = json.loads(path.read_text())
        status["processes"][4:6] = status["processes"][5:3:-1]
        path.write_text(json.dumps(status))
        self.assert_inconclusive("out of order")

    def test_existing_output_is_not_overwritten(self):
        with self.assertRaises(SystemExit):
            run_in(self.build, self.out)


class Failures(unittest.TestCase):
    def test_first_failure_stops_the_run_and_keeps_partial_data(self):
        build = patched(FAKE_HOST.replace(
            "for line in sys.stdin:\n",
            "for line in sys.stdin:\n    if native and len(line.split()) == 3: sys.exit(2)\n"))
        self.addCleanup(shutil.rmtree, build)
        out = build / "out"
        with self.assertRaises(SystemExit):
            run_in(build, out)
        status = json.loads((out / "status.json").read_text())
        self.assertFalse(status["complete"])
        self.assertEqual([p["name"] for p in status["processes"]],
                         ["embedded/conditioning", "native/conditioning"])
        self.assertEqual(analyze(out)["verdict"], "Inconclusive")


if __name__ == "__main__":
    unittest.main()
