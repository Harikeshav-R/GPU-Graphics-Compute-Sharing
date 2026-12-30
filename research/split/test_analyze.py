"""Synthetic E12 collections for analyze.py, replayed by the real CPU oracle with a few rounds.
Run from research/split: python3 -B -m unittest test_analyze"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import analyze as S

D = S.D
M32 = 0xffffffff
MS = 1000000
DUAL = MS + 100000
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
MARKERS = {"A": "devices=1 gfx_owner=0 ptx_owner=0 idle_gl=0",
           "B": "devices=2 gfx_owner=0 ptx_owner=1 idle_gl=0",
           "C": "devices=1 gfx_owner=0 ptx_owner=0 idle_gl=1",
           "D": "devices=2 gfx_owner=0 ptx_owner=0 idle_gl=0"}
REVISION = "325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6"


def chain(x):
    for _ in range(D.ROUNDS["base"]):
        x = ((x ^ (x >> 16)) * 1664525 + 1013904223) & M32
    return x


def sha(data):
    return hashlib.sha256(data).hexdigest()


def log_lines(cell):
    lines = ["host: mode=base route=compute", "split: cell=%s %s" % (cell, MARKERS[cell]),
             "host: uuid_match=1",
             'host: device="GPU" api=1.4.0 driver=1 loader=1.4.0',
             "host: chosen gfx_family=0 gfx_index=0 ptx_family=2 ptx_index=0 priority=1.0",
             "host: backend=embedded launch=VK_NV_cuda_kernel_launch module=base.ptx "
             "function=chain output=host_coherent wait=fence"]
    if cell in "BD":
        lines.append("split: distinct_devices=1 identical_config=1")
    if cell == "C":
        lines += ["bridge: egl_uuid_match=1 gl_uuid_match=1", "bridge: gl_vendor=NVIDIA"]
    return lines + ["host: wrong_seed_rejected side=gfx", "host: wrong_seed_rejected side=ptx"]


class Collection(unittest.TestCase):
    """A complete job directory: research sources, manifest, build record and OUT."""

    def setUp(self):
        patch = mock.patch.dict(D.ROUNDS, {"base": 3})
        patch.start()
        self.addCleanup(patch.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.research = root / "research"
        self.job = root / "job" / "split"
        self.out = self.job / "out"
        self.out.mkdir(parents=True)
        self.compresses = set("ABCD")  # cells whose dual arms overlap

    def elapsed(self, cell, arm):
        if arm in ("gfx", "ptx"):
            return MS
        if arm in ("gp", "pg") or cell not in self.compresses:
            return 2 * MS
        return DUAL

    def collect(self, edit=None, edit_log=None):
        """edit(process, row) may change a row, edit_log(process, lines) a stderr;
        process is (restart, cell)."""
        snapshot = {"exit": 0, "output": "header\n" + ",".join(
            ["x"] * (S.E.CLOCK_FIELDS - 1) + ["Disabled"])}
        records, names = [], []
        for restart, cells in enumerate(ORDER):
            for position, cell in enumerate(cells):
                name = "restart%d/%s" % (restart, cell)
                lines = [D.A.HEADER]
                for block, arm, seed in D.schedule(restart):
                    on_gfx, on_ptx = (n > 0 for n in D.A.CHECKED[arm])
                    row = {"block": block, "arm": arm, "seed": seed, "rounds": D.ROUNDS["base"],
                           "elapsed": self.elapsed(cell, arm),
                           "skew": 1000 if arm.startswith("dual") else 0,
                           "gfx": [chain(seed ^ 0x80000000)] if on_gfx else [],
                           "ptx": [chain((seed + i) & M32) for i in range(32)] if on_ptx else []}
                    if edit:
                        edit((restart, cell), row)
                    if row.get("drop"):
                        continue
                    lines.append("%d,%s,%d,%d,%d,%d,%d,%d,%d,%s" % (
                        block, arm, row["seed"], row["rounds"], row["rounds"], row["elapsed"],
                        row["skew"], on_gfx, 32 * on_ptx,
                        ":".join(map(str, row["gfx"] + row["ptx"]))))
                log = log_lines(cell)
                if edit_log:
                    edit_log((restart, cell), log)
                record = {"name": name, "cell": cell, "restart": restart, "position": position,
                          "argv": ["./host", cell], "exit": 0, "rows": len(lines) - 1,
                          "clocks_before": snapshot, "clocks_after": snapshot}
                (self.out / name).parent.mkdir(exist_ok=True)
                for suffix, text in (("csv", lines), ("stderr", log)):
                    data = ("\n".join(text) + "\n").encode()
                    (self.out / (name + "." + suffix)).write_bytes(data)
                    record[suffix + "_sha256"] = sha(data)
                records.append(record)
                names.append(name)
        self.write_hashes()
        protocol = {"master_seed": 42, "mode": "base", "restarts": 4, "blocks": 8,
                    "warmup_blocks": 2, "rounds": D.ROUNDS["base"], "cells": list("ABCD"),
                    "order": names}
        self.write_json("provenance.json", {"experiment": "e12", "revision": REVISION,
                                            "sha256": self.hashes, "protocol": protocol})
        self.write_json("status.json", {"experiment": "e12", "complete": True, "error": None,
                                        "processes": records})

    def write_hashes(self):
        self.hashes, manifest, build = {}, [], []
        for key in S.SOURCES:
            relative = S.research_path(key)
            data = ("source " + relative).encode()
            (self.research / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.research / relative).write_bytes(data)
            self.hashes[key] = sha(data)
            manifest.append("%s  %s\n" % (sha(data), relative))
        e07_ptx = self.research / S.B.E07_PTX
        e07_ptx.parent.mkdir(parents=True, exist_ok=True)
        e07_ptx.write_bytes(b"ptx")
        for key in S.BUILT:
            if key in S.SAME_AS_SOURCE:
                digest = self.hashes[S.SAME_AS_SOURCE[key]]
            else:
                digest = sha(b"ptx" if key == "base.ptx" else key.encode())
            self.hashes[key] = digest
            build.append("%s  %s\n" % (digest, key))
        staged = (REVISION + "\n").encode()
        (self.job.parent / "base-revision").write_bytes(staged)
        self.hashes["../base-revision"] = sha(staged)
        manifest.append("%s  base-revision\n" % sha(staged))
        (self.job.parent / "manifest.sha256").write_text("".join(manifest))
        (self.job / "build.sha256").write_text("".join(build))

    def write_json(self, name, value):
        (self.out / name).write_text(json.dumps(value))

    def read_json(self, name):
        return json.loads((self.out / name).read_text())

    def analyze(self):
        return S.analyze(self.out, self.research)

    def run_study(self, edit=None, edit_log=None):
        self.collect(edit, edit_log)
        return self.analyze()


def mixed(cell):
    """One restart of a compressing cell does not compress."""
    def edit(process, row):
        if process == (2, cell) and row["arm"].startswith("dual"):
            row["elapsed"] = 2 * MS
    return edit


class Verdicts(Collection):
    def verdict(self, compresses, edit=None):
        self.compresses = set(compresses)
        result = self.run_study(edit)
        self.assertEqual(result["reasons"], [])
        return result["verdict"]

    def test_active_split_that_compresses_is_retained_whatever_d_does(self):
        for compresses in ("ABCD", "ABC", "AB"):
            self.assertEqual(self.verdict(compresses), S.RETAINED)

    def test_loss_needs_the_idle_second_device_to_compress(self):
        self.assertEqual(self.verdict("AD"), S.LOSS)
        self.assertEqual(self.verdict("ACD"), S.LOSS)

    def test_loss_with_idle_second_device_also_failing_is_not_isolated(self):
        self.assertEqual(self.verdict("AC"), S.NOT_ISOLATED)

    def test_mixed_b_or_d_is_unresolved(self):
        self.assertEqual(self.verdict("ABCD", mixed("B")), S.UNRESOLVED)
        self.assertEqual(self.verdict("ACD", mixed("D")), S.UNRESOLVED)

    def test_failed_positive_control(self):
        self.assertEqual(self.verdict("BCD"), S.INCONCLUSIVE)
        self.assertEqual(self.verdict("ABCD", mixed("A")), S.INCONCLUSIVE)

    def test_idle_gl_label_is_reported_and_does_not_change_the_verdict(self):
        self.compresses = set("ABD")
        result = self.run_study()
        self.assertEqual((result["verdict"], result["idle_gl_cell_C"]), (S.RETAINED, S.E.NOT_MET))
        self.assertEqual(self.verdict("ABCD", mixed("C")), S.RETAINED)

    def test_report_holds_times_ratios_and_variability(self):
        self.compresses = set("AD")
        result = self.run_study()
        cell = result["conditions"]["A"]
        self.assertEqual((cell["restarts"][0]["C"], cell["restarts"][0]["range_ns"]["dual_gp"]),
                         (0.55, [DUAL, DUAL]))
        self.assertEqual(cell["across_restarts_ns"]["dual_pg"]["median"], DUAL)
        self.assertEqual(result["comparability"]["restarts"][3]["ratios"]["B/D"]["dual_gp"],
                         2 * MS / DUAL)

    def test_compression_threshold_is_inclusive(self):
        for dual, expected in ((1600000, S.RETAINED), (1600001, S.NOT_ISOLATED)):
            def edit(process, row):
                if process[1] in "BD" and row["arm"].startswith("dual"):
                    row["elapsed"] = dual

            self.assertEqual(self.verdict("ABCD", edit), expected)

    def test_skew_failure_in_any_cell_including_c_is_inconclusive(self):
        for cell in "BC":
            def edit(process, row):
                if process == (3, cell) and row["arm"] == "dual_pg" and row["block"] < 4:
                    row["skew"] = MS // 10  # exactly 10% of the shorter solo fails

            result = self.run_study(edit)
            self.assertEqual(result["verdict"], S.INCONCLUSIVE)
            self.assertEqual(result["conditions"][cell]["verdict"], S.INCONCLUSIVE)

    def shifted(self, gfx_ns):
        """Restart 1, gfx solo of the given cells changed."""
        def edit(process, row):
            if process[0] == 1 and process[1] in gfx_ns and row["arm"] == "gfx":
                row["elapsed"] = gfx_ns[process[1]]

        return self.run_study(edit)

    def test_each_cell_within_1_10_of_a(self):
        for cell, pairs in (("B", {"B": 1100000, "D": 1050000}), ("C", {"C": 1100000}),
                            ("D", {"D": 1100000, "B": 1050000})):
            self.assertEqual(self.shifted(pairs)["verdict"], S.RETAINED, cell)
            result = self.shifted(dict(pairs, **{cell: 1100001}))
            self.assertEqual(result["verdict"], S.INCONCLUSIVE, cell)
            self.assertFalse(result["comparability"]["restarts"][1]["within"][cell + "/A"])

    def test_b_and_d_within_1_10_of_each_other(self):
        result = self.shifted({"B": 1080000, "D": 950000})  # both within 1.10 of A
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertEqual(result["comparability"]["restarts"][1]["within"],
                         {"B/A": True, "C/A": True, "D/A": True, "B/D": False})


class GlobalValidity(Collection):
    def assert_global(self, result, fragment):
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertNotIn("conditions", result)
        self.assertTrue(any(fragment in r for r in result["reasons"]), result["reasons"])

    def test_missing_cell(self):
        self.collect()
        status = self.read_json("status.json")
        status["processes"] = [p for p in status["processes"] if p["name"] != "restart2/D"]
        self.write_json("status.json", status)
        self.assert_global(self.analyze(), "missing or out of order")

    def test_wrong_work(self):
        for key, value, fragment in (("drop", True, "47 rows"), ("rounds", 4, "schedule"),
                                     ("seed", 1, "schedule")):
            def edit(process, row):
                if process == (1, "B") and row["block"] == 0 and row["arm"] == "gfx":
                    row[key] = value

            self.assert_global(self.run_study(edit), fragment)

    def test_one_wrong_output_word_in_a_warmup_row(self):
        for side in ("gfx", "ptx"):
            def edit(process, row):
                if process == (0, "B") and row["block"] == 0 and row["arm"] == "dual_gp":
                    row[side][-1] ^= 1

            self.assert_global(self.run_study(edit), "differ from the replay")

    def test_oracle_that_accepts_the_wrong_seed(self):
        self.collect()
        with mock.patch.object(S.E, "verify", lambda requests: [True] * len(requests)):
            self.assert_global(self.analyze(), "negative control")

    def test_cell_labels_and_device_gates(self):
        def replace(cell, old, new):
            def edit_log(process, log):
                if process == (2, cell):
                    if new is None:
                        log[:] = [line for line in log if old not in line]
                    else:
                        log[:] = [line.replace(old, new) for line in log]
            return edit_log

        def add(cell, text):
            def edit_log(process, log):
                if process == (2, cell):
                    log.append(text)
            return edit_log

        for edit_log, fragment in (
                (replace("B", "ptx_owner=1", "ptx_owner=0"), "cell marker"),
                (replace("D", "cell=D", "cell=B"), "cell marker"),
                (replace("B", "distinct_devices", None), "two-device"),
                (replace("D", "identical_config=1", "identical_config=0"), "two-device"),
                (add("A", "split: distinct_devices=1 identical_config=1"), "two-device"),
                (replace("C", "egl_uuid_match", None), "GL device match"),
                (add("D", "bridge: egl_uuid_match=1 gl_uuid_match=1"), "GL device match"),
                (replace("A", "host: uuid_match", None), "uuid_match"),
                (replace("B", "ptx_family=2", "ptx_family=0"), "queue choice"),
                (replace("C", "side=ptx", None), "side=ptx")):
            self.assert_global(self.run_study(edit_log=edit_log), fragment)

    def test_provenance(self):
        def zero_first_digest(data):
            return b"0" * 64 + data[64:]

        def append(data):
            return data + b"\n"

        for path, change, fragment in (
                ("job/split/build.sha256", zero_first_digest, "build record"),
                ("job/base-revision", append, "base-revision"),
                ("research/split/host.cpp", append, "local source"),
                ("research/" + S.B.E07_PTX, append, "E07 PTX")):
            self.collect()
            target = self.research.parent / path
            target.write_bytes(change(target.read_bytes()))
            self.assert_global(self.analyze(), fragment)

    def test_one_process_on_another_gpu_driver_or_configuration(self):
        def smi(end, values):
            self.collect()
            status = self.read_json("status.json")
            snapshot = status["processes"][5][end]
            fields = snapshot["output"].splitlines()[-1].split(",")
            fields[1:3] = values
            snapshot["output"] = "header\n" + ",".join(fields)
            self.write_json("status.json", status)
            return self.analyze()

        for end in ("clocks_before", "clocks_after"):
            for values in (["other", "x"], ["x", "other"]):
                self.assert_global(smi(end, values), "GPU name or driver")

        def log_change(cell, old, new):
            def edit_log(process, log):
                if process == (2, cell):
                    log[:] = [line.replace(old, new) for line in log]
            return edit_log

        for cell in "ABCD":
            self.assert_global(self.run_study(edit_log=log_change(cell, "driver=1", "driver=2")),
                               "host configuration")
        self.assert_global(self.run_study(edit_log=log_change("C", "=NVIDIA", "=other")),
                           "GL implementation")

    def test_other_base_revision(self):
        self.collect()
        provenance = self.read_json("provenance.json")
        other = REVISION[:-1] + "0"  # same abbreviation, another commit
        (self.job.parent / "base-revision").write_text(other + "\n")
        digest = sha((other + "\n").encode())
        manifest = self.job.parent / "manifest.sha256"
        manifest.write_text(manifest.read_text().replace(
            provenance["sha256"]["../base-revision"], digest))
        provenance["sha256"]["../base-revision"] = digest
        provenance["revision"] = other
        self.write_json("provenance.json", provenance)
        self.assert_global(self.analyze(), "preregistered base")


if __name__ == "__main__":
    unittest.main()
