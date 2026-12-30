"""Synthetic E11 collections for analyze.py, replayed by the real CPU oracle with a few rounds.
Run from research/bridge: python3 -B -m unittest test_analyze"""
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
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
CELLS = {"A": ("vk", "compute"), "B": ("vk", "native"),
         "C": ("gl", "compute"), "D": ("gl", "native")}


def chain(x):
    for _ in range(D.ROUNDS["base"]):
        x = ((x ^ (x >> 16)) * 1664525 + 1013904223) & M32
    return x


def sha(data):
    return hashlib.sha256(data).hexdigest()


def log_lines(gfx, route):
    if route == "native":
        index, family = "native", 2
        backend = ("host: backend=native context=primary stream_flags=0x1 cuda_driver=12060 "
                   "module=base.ptx function=chain output=mapped_pinned_host wait=poll")
    else:
        index, family = "0", 2
        backend = ("host: backend=embedded launch=VK_NV_cuda_kernel_launch module=base.ptx "
                   "function=chain output=host_coherent wait=fence")
    lines = ["host: mode=base route=%s" % route, "bridge: gfx=%s route=%s" % (gfx, route),
             "host: uuid_match=1",
             "host: chosen gfx_family=0 gfx_index=0 ptx_family=%d ptx_index=%s priority=1.0"
             % (family, index), backend]
    if gfx == "gl":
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
        self.research = Path(tmp.name) / "research"
        self.job = Path(tmp.name) / "job"
        self.out = self.job / "out"
        self.out.mkdir(parents=True)
        # elapsed ns per cell and arm; `compresses` picks the cells whose dual arms overlap
        self.compresses = {"A", "C"}

    def elapsed(self, cell, arm):
        if arm in ("gfx", "ptx"):
            return MS
        if arm in ("gp", "pg") or cell not in self.compresses:
            return 2 * MS
        return MS + 100000

    def collect(self, edit=None, edit_log=None):
        """edit(process, row) may change a row, edit_log(process, lines) a stderr;
        process is (restart, cell)."""
        snapshot = {"exit": 0, "output": "header\n" + ",".join(
            ["x"] * (S.E.CLOCK_FIELDS - 1) + ["Disabled"])}
        records, names = [], []
        for restart, cells in enumerate(ORDER):
            for position, cell in enumerate(cells):
                gfx, route = CELLS[cell]
                name = "restart%d/%s-%s" % (restart, gfx, route)
                lines = [S.D.A.HEADER]
                for block, arm, seed in D.schedule(restart):
                    on_gfx, on_ptx = (n > 0 for n in D.A.CHECKED[arm])
                    row = {"block": block, "arm": arm, "seed": seed,
                           "elapsed": self.elapsed(cell, arm),
                           "skew": 1000 if arm.startswith("dual") else 0,
                           "gfx": [chain(seed ^ 0x80000000)] if on_gfx else [],
                           "ptx": [chain((seed + i) & M32) for i in range(32)] if on_ptx else []}
                    if edit:
                        edit((restart, cell), row)
                    if row.get("drop"):
                        continue
                    lines.append("%d,%s,%d,%d,%d,%d,%d,%d,%d,%s" % (
                        block, arm, row["seed"], D.ROUNDS["base"], D.ROUNDS["base"],
                        row["elapsed"], row["skew"], on_gfx, 32 * on_ptx,
                        ":".join(map(str, row["gfx"] + row["ptx"]))))
                log = log_lines(gfx, route)
                if edit_log:
                    edit_log((restart, cell), log)
                record = {"name": name, "cell": cell, "gfx": gfx, "route": route,
                          "restart": restart, "position": position,
                          "argv": ["./host", "base", route, gfx], "exit": 0,
                          "rows": len(lines) - 1,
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
                    "warmup_blocks": 2, "rounds": D.ROUNDS["base"],
                    "cells": {c: list(v) for c, v in CELLS.items()}, "order": names}
        self.write_json("provenance.json", {"experiment": "e11", "sha256": self.hashes,
                                            "protocol": protocol})
        self.write_json("status.json", {"experiment": "e11", "complete": True, "error": None,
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
        e07_ptx = self.research / S.E07_PTX
        e07_ptx.parent.mkdir(parents=True, exist_ok=True)
        e07_ptx.write_bytes(b"ptx")
        for key in S.BUILT:
            if key in S.SAME_AS_SOURCE:
                digest = self.hashes[S.SAME_AS_SOURCE[key]]
            else:
                digest = sha(b"ptx" if key == "base.ptx" else key.encode())
            self.hashes[key] = digest
            build.append("%s  %s\n" % (digest, key))
        (self.job / "manifest.sha256").write_text("".join(manifest))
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


class Verdicts(Collection):
    def verdict(self, edit=None):
        result = self.run_study(edit)
        self.assertEqual(result["reasons"], [])
        return result["verdict"]

    def test_contrast_transfers(self):
        result = self.run_study()
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["verdict"], S.TRANSFERS)
        cell = result["conditions"]["C"]
        self.assertEqual((cell["gfx"], cell["route"], cell["verdict"]),
                         ("gl", "compute", S.E.COMPRESSION))
        self.assertEqual(cell["restarts"][0]["medians_ns"]["dual_gp"], MS + 100000)
        self.assertEqual(cell["restarts"][0]["C"], 0.55)

    def test_no_transfer(self):
        self.compresses = {"A"}
        self.assertEqual(self.verdict(), S.NO_TRANSFER)

    def test_native_gl_candidate_needs_followup_whatever_embedded_gl_does(self):
        for compresses in ({"A", "D"}, {"A", "C", "D"}):
            self.compresses = compresses
            self.assertEqual(self.verdict(), S.FOLLOW_UP)

    def test_mixed_gl_embedded_is_unresolved(self):
        def edit(process, row):
            if process == (2, "C") and row["arm"].startswith("dual"):
                row["elapsed"] = 2 * MS

        self.assertEqual(self.verdict(edit), S.UNRESOLVED)

    def test_positive_control_failures(self):
        for compresses in ({"C"}, {"A", "B", "C"}):
            self.compresses = compresses
            self.assertEqual(self.verdict(), S.INCONCLUSIVE)

    def test_compression_threshold_is_inclusive(self):
        for dual, expected in ((1600000, S.TRANSFERS), (1600001, S.INCONCLUSIVE)):
            def edit(process, row):
                if process[1] in "AC" and row["arm"].startswith("dual"):
                    row["elapsed"] = dual

            self.assertEqual(self.verdict(edit), expected)

    def test_skew_failure_in_one_restart_and_order(self):
        def edit(process, row):
            if process == (3, "D") and row["arm"] == "dual_pg" and row["block"] < 4:
                row["skew"] = MS // 10  # exactly 10% of the shorter solo fails

        result = self.run_study(edit)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertEqual(result["conditions"]["D"]["verdict"], S.INCONCLUSIVE)
        self.assertEqual(result["conditions"]["D"]["restarts"][3]["skew_ok_rows"]["dual_pg"], 4)

    def test_unbalanced_solos_make_the_cell_inconclusive(self):
        for ptx, expected in ((1500000, "valid"), (1500001, S.INCONCLUSIVE)):
            def edit(process, row):
                if row["arm"] == "ptx":
                    row["elapsed"] = ptx
                elif row["arm"] in ("gp", "pg") or (row["arm"].startswith("dual")
                                                    and process[1] in "BD"):
                    row["elapsed"] = MS + ptx
                elif row["arm"].startswith("dual"):
                    row["elapsed"] = ptx

            result = self.run_study(edit)
            self.assertEqual(result["verdict"] == S.INCONCLUSIVE, expected == S.INCONCLUSIVE)
            self.assertEqual(result["conditions"]["A"]["restarts"][0]["solo_balanced"],
                             expected == "valid")

    def solo_shift(self, cells, restart, ns):
        def edit(process, row):
            if process[0] == restart and process[1] in cells and row["arm"] == "gfx":
                row["elapsed"] = ns

        return self.run_study(edit)

    def test_route_solos_within_1_10_in_each_backend(self):
        for cell in ("B", "D"):
            self.assertEqual(self.solo_shift(cell, 1, 1100000)["verdict"], S.TRANSFERS)
            result = self.solo_shift(cell, 1, 1100001)
            self.assertEqual(result["verdict"], S.INCONCLUSIVE)
            self.assertFalse(result["comparability"]["comparable"])

    def test_embedded_solos_within_1_25_across_backends(self):
        self.assertEqual(self.solo_shift("CD", 2, 1250000)["verdict"], S.TRANSFERS)
        result = self.solo_shift("CD", 2, 1250001)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertFalse(result["comparability"]["restarts"][2]["embedded_vk_gl"])


class GlobalValidity(Collection):
    def assert_global(self, result, fragment):
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertNotIn("conditions", result)
        self.assertTrue(any(fragment in r for r in result["reasons"]), result["reasons"])

    def test_missing_row(self):
        def edit(process, row):
            if process == (1, "B") and row["block"] == 0 and row["arm"] == "gfx":
                row["drop"] = True

        self.assert_global(self.run_study(edit), "47 rows")

    def test_wrong_seed_in_row(self):
        def edit(process, row):
            if process == (1, "C") and row["block"] == 4 and row["arm"] == "gp":
                row["seed"] ^= 1

        self.assert_global(self.run_study(edit), "does not match schedule")

    def test_one_wrong_output_word_in_a_warmup_row(self):
        for side in ("gfx", "ptx"):
            def edit(process, row):
                if process == (0, "D") and row["block"] == 0 and row["arm"] == "dual_gp":
                    row[side][-1] ^= 1

            self.assert_global(self.run_study(edit), "differ from the replay")

    def test_oracle_that_accepts_the_wrong_seed(self):
        self.collect()
        with mock.patch.object(S.E, "verify", lambda requests: [True] * len(requests)):
            self.assert_global(self.analyze(), "negative control")

    def test_gates(self):
        def without(fragment):
            def edit_log(process, log):
                if process == (2, "C"):
                    log[:] = [line for line in log if fragment not in line]
            return edit_log

        for fragment in ("egl_uuid_match", "bridge: gfx=", "host: uuid_match",
                         "side=gfx", "backend="):
            self.assert_global(self.run_study(edit_log=without(fragment)), "restart2/gl-compute")

        def gl_in_vk(process, log):
            if process == (0, "A"):
                log.append("bridge: egl_uuid_match=1 gl_uuid_match=1")

        self.assert_global(self.run_study(edit_log=gl_in_vk), "restart0/vk-compute")

    def test_process_order_and_exit(self):
        self.collect()
        status = self.read_json("status.json")
        status["processes"][0:2] = status["processes"][1::-1]
        self.write_json("status.json", status)
        self.assert_global(self.analyze(), "out of order")
        self.collect()
        status = self.read_json("status.json")
        status["processes"][5]["exit"] = 3
        self.write_json("status.json", status)
        self.assert_global(self.analyze(), "exit status 3")

    def test_output_changed_after_collection(self):
        self.collect()
        with open(self.out / "restart0/vk-compute.csv", "a") as f:
            f.write("\n")
        self.assert_global(self.analyze(), "changed since")

    def test_manifest_at_the_stage_root(self):
        self.collect()
        (self.job / "manifest.sha256").rename(self.job.parent / "manifest.sha256")
        self.assertEqual(self.analyze()["verdict"], S.TRANSFERS)

    def test_source_differs_from_local(self):
        self.collect()
        (self.research / "bridge/gl.cpp").write_text("edited")
        self.assert_global(self.analyze(), "bridge/gl.cpp")

    def test_binary_differs_from_build_record(self):
        self.collect()
        provenance = self.read_json("provenance.json")
        provenance["sha256"]["host"] = "0" * 64
        self.write_json("provenance.json", provenance)
        self.assert_global(self.analyze(), "host")

    def test_ptx_differs_from_e07(self):
        self.collect()
        (self.research / S.E07_PTX).write_bytes(b"other")
        self.assert_global(self.analyze(), "E07 PTX")


if __name__ == "__main__":
    unittest.main()
