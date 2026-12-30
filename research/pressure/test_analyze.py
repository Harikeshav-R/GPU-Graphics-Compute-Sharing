"""Synthetic collections for analyze.py; no GPU. From research/pressure/:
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

P = S.P
SOLO = P.TARGET_NS
LOG = ["host: uuid_match=1",
       "host: chosen gfx_family=0 gfx_index=0 ptx_family=2 ptx_index=0 priority=1.0", S.BACKEND,
       "host: wrong_seed_rejected side=gfx", "host: wrong_seed_rejected side=ptx"]
SNAPSHOT = {"exit": 0, "output": "header\n" + ",".join(["x"] * (S.CLOCK_FIELDS - 1)
                                                      + ["Disabled"])}


def timing(row):
    """Solo 3 ms, serial the sum, dual 4.5 ms: C = Q = 0.75."""
    arm = row["arm"]
    row["elapsed"] = SOLO if arm in S.SIDES else 2 * SOLO if arm in S.SERIALS else 3 * SOLO // 2
    row["skew"] = 1000 if arm in S.DUALS else 0
    row["ready"] = row["elapsed"]


def collect(out, study, edit=None, edit_log=None):
    """Write a complete collection. edit(process, row) may change a row's timing after the
    default; edit_log(process, lines) a process's stderr. Returns the words of a row as 0s."""
    locked = {"gfx": {w: P.INITIAL_GFX[w] for w in P.STUDIES[study]["widths"]},
              "ptx": {b: P.INITIAL_PTX[b] for b in P.STUDIES[study]["blocks"]}}
    processes = []
    for name in S.PROCESSES:
        if name == "pilot":
            requests = P.conditioning(P.RESTARTS) + [
                q for _, _, qs in P.calibration(study) for q in qs]
        else:
            r = int(name[-1])
            requests = P.conditioning(r) + P.schedule(study, r, locked)
        lines = [P.HEADER]
        for request in requests:
            row = dict(zip(P.REQUEST, request))
            timing(row)
            if edit:
                edit(name, row)
            gfx, ptx = (n > 0 for n in S.A.CHECKED[row["arm"]])
            lines.append(",".join(map(str, request + (
                row["elapsed"], row["skew"], row["ready"], row["width"] ** 2 * gfx,
                row["blocks"] * 256 * ptx, ":".join(["0"] * (P.WORDS * (gfx + ptx)))))))
        log = list(LOG)
        if edit_log:
            edit_log(name, log)
        record = {"name": name, "argv": ["./host"], "exit": 0, "rows": len(requests),
                  "clocks_before": SNAPSHOT, "clocks_after": SNAPSHOT}
        for suffix, text in (("csv", lines), ("stderr", log)):
            data = ("\n".join(text) + "\n").encode()
            (out / (name + "." + suffix)).write_bytes(data)
            record[suffix + "_sha256"] = hashlib.sha256(data).hexdigest()
        processes.append(record)
    sha = {n: "0" * 64 for n in S.HASHES}
    protocol = {"master_seed": S.A.MASTER_SEED, "restarts": P.RESTARTS, "blocks": P.BLOCKS,
                "warmup_blocks": P.WARMUP_BLOCKS, "conditioning_rows": P.CONDITIONING_ROWS,
                "calibration_rows": P.CALIBRATION_ROWS,
                "calibration_discard": P.CALIBRATION_DISCARD, "target_ns": P.TARGET_NS,
                "round_limits": P.ROUND_LIMITS, "cells": P.cells(study)}
    for name, data in (
            ("provenance.json", {"study": study, "sha256": sha, "protocol": protocol}),
            ("status.json", {"study": study, "complete": True, "error": None,
                             "processes": processes}),
            ("lock.json", {"gfx_rounds": locked["gfx"], "ptx_rounds": locked["ptx"],
                           "sha256": sha})):
        (out / name).write_text(json.dumps(data))


def at(row, width=64, path="deferred", shared=0, blocks=None):
    """True for a measured-cell row of the given cell (any block count unless given)."""
    return (row["block"] < P.BLOCKS and row["width"] == width and row["path"] == path
            and row["shared"] == shared and blocks in (None, row["blocks"]))


class Synthetic(unittest.TestCase):
    """Output words are not replayed here (see Replay)."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        patch = mock.patch.object(S, "verify", lambda requests: [True] * len(requests))
        patch.start()
        self.addCleanup(patch.stop)

    def analyze(self, study="e09b", edit=None, edit_log=None):
        collect(self.out, study, edit, edit_log)
        return S.analyze(self.out)

    def cell(self, result, width=64, shared=0, path="deferred", blocks=1024):
        found, = [c for c in result["cells"] if (c["width"], c["shared"], c["path"], c["blocks"])
                  == (width, shared, path, blocks)]
        return found


class Verdicts(Synthetic):
    def test_e09_reports_cells_references_and_paths(self):
        result = self.analyze("e09")
        self.assertEqual((result["verdict"], result["reasons"]), ("Reported per cell", []))
        self.assertEqual({c["verdict"] for c in result["cells"]}, {S.COMPRESSION})
        self.assertEqual(len(result["cells"]), 18)
        self.assertEqual([len(c["restarts"]) for c in result["references"]], [4, 4])
        self.assertNotIn("verdict", result["references"][0])
        self.assertEqual({(p["elapsed"], p["ready"]) for p in result["paths"]},
                         {(S.NOT_MATERIAL, S.NOT_MATERIAL)})

    def test_c_at_the_threshold_passes_and_above_it_does_not(self):
        def edit(name, row):
            if at(row) and row["arm"] in S.DUALS:
                row["elapsed"] = row["ready"] = 4800000  # 0.8 x 6 ms
            if at(row, 256) and row["arm"] == "dual_pg":
                row["elapsed"] = row["ready"] = 4800001

        result = self.analyze(edit=edit)
        self.assertEqual(self.cell(result)["verdict"], S.COMPRESSION)
        self.assertEqual(self.cell(result, 256)["verdict"], S.NOT_MET)

    def test_one_failing_restart_is_mixed(self):
        def edit(name, row):
            if name == "restart2" and at(row) and row["arm"] == "dual_gp":
                row["elapsed"] = row["ready"] = 2 * SOLO

        self.assertEqual(self.cell(self.analyze(edit=edit))["verdict"], S.MIXED)

    def test_warmup_blocks_do_not_count(self):
        def edit(name, row):
            if row["block"] < P.WARMUP_BLOCKS:
                row["elapsed"] = row["ready"] = 1000
                row["skew"] = 0

        self.assertEqual(self.cell(self.analyze(edit=edit))["verdict"], S.COMPRESSION)

    def solo_verdict(self, gfx, ptx):
        def edit(name, row):
            if at(row) and row["arm"] in S.SIDES:
                row["elapsed"] = row["ready"] = gfx if row["arm"] == "gfx" else ptx

        return self.cell(self.analyze(edit=edit))["verdict"]

    def test_solo_band_and_balance_are_inclusive(self):
        for gfx, ptx, eligible in ((2400000, 3000000, True), (2399999, 2400000, False),
                                   (3600000, 3600000, True), (3600001, 3600000, False),
                                   (3000001, 2400000, False)):
            with self.subTest(gfx=gfx, ptx=ptx):
                self.assertEqual(self.solo_verdict(gfx, ptx) != S.INCONCLUSIVE, eligible)

    def test_skew_needs_five_of_six_rows_below_a_tenth_in_each_order(self):
        for bad_blocks, skew, eligible in (((2,), 300000, True), ((2, 3), 300000, False),
                                           ((2, 3), 299999, True)):
            with self.subTest(bad_blocks=bad_blocks, skew=skew):
                def edit(name, row):
                    if at(row) and row["arm"] == "dual_pg" and row["block"] in bad_blocks:
                        row["skew"] = skew

                verdict = self.cell(self.analyze(edit=edit))["verdict"]
                self.assertEqual(verdict, S.COMPRESSION if eligible else S.INCONCLUSIVE)

    def test_path_improvement_is_judged_on_elapsed_and_ready_separately(self):
        def edit(name, row):
            if row["arm"] not in S.DUALS:
                return
            if at(row, 64, "transition", blocks=1):
                row["elapsed"] = 4050000  # 0.9 x inline
                row["ready"] = 4500000
            if at(row, 64, "deferred", blocks=1):
                row["elapsed"] = row["ready"] = 4050001

        result = self.analyze("e09", edit)
        verdicts = {(p["width"], p["blocks"], p["path"]): (p["elapsed"], p["ready"])
                    for p in result["paths"]}
        self.assertEqual(verdicts[64, 1, "transition"], (S.IMPROVEMENT, S.NOT_MATERIAL))
        self.assertEqual(verdicts[64, 1, "deferred"], (S.NOT_MATERIAL, S.NOT_MATERIAL))

    def test_path_comparison_needs_the_inline_cell_eligible(self):
        def edit(name, row):
            if at(row, 64, "inline", blocks=1) and row["arm"] == "gfx":
                row["elapsed"] = row["ready"] = 2000000

        paths = self.analyze("e09", edit)["paths"]
        self.assertEqual({p["elapsed"] for p in paths if (p["width"], p["blocks"]) == (64, 1)},
                         {S.INCONCLUSIVE})
        self.assertEqual({p["elapsed"] for p in paths if (p["width"], p["blocks"]) == (64, 16)},
                         {S.NOT_MATERIAL})

    def test_reservation_benefit_is_not_gated_by_the_capped_solo(self):
        def edit(name, row):
            if at(row, row["width"], shared=49152) and row["arm"] == "ptx":
                row["elapsed"] = row["ready"] = 2 * SOLO
            if at(row, row["width"]) and row["arm"] in S.DUALS:
                # capped/uncapped = 4.5 / 5 = 0.9 at width 64, just above at width 256
                row["ready"] = 5000000 - (row["width"] == 256)

        result = self.analyze(edit=edit)
        narrow, wide = result["reservation"]
        self.assertEqual((narrow["verdict"], wide["verdict"]), (S.BENEFIT, S.NOT_MATERIAL))
        self.assertEqual(narrow["restarts"][0]["ptx_solo_penalty"], 2.0)
        self.assertEqual(self.cell(result, shared=49152)["verdict"], S.INCONCLUSIVE)

    def test_reservation_needs_the_uncapped_solo_and_both_skews(self):
        def edit(name, row):
            if at(row, 64) and row["arm"] == "ptx":
                row["elapsed"] = row["ready"] = 2 * SOLO
            if at(row, 256, shared=49152) and row["arm"] == "dual_gp":
                row["skew"] = SOLO

        result = self.analyze(edit=edit)
        self.assertEqual([r["verdict"] for r in result["reservation"]], [S.INCONCLUSIVE] * 2)


class Failures(Synthetic):
    def assert_invalid(self, result, needle):
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertTrue(any(needle in r for r in result["reasons"]), result["reasons"])
        for entry in result["cells"] + result["reservation"]:
            self.assertEqual(entry["verdict"], S.INCONCLUSIVE)

    def rewrite(self, name, change):
        data = json.loads((self.out / name).read_text())
        change(data)
        (self.out / name).write_text(json.dumps(data))
        return S.analyze(self.out)

    def test_json_records(self):
        cases = (
            ("status.json", lambda d: d.update(complete=False), "run incomplete"),
            ("status.json", lambda d: d["processes"].pop(), "missing or out of order"),
            ("status.json", lambda d: d["processes"][2].update(exit=3), "exit status 3"),
            ("status.json", lambda d: d["processes"][1].update(rows=1), "recorded"),
            ("status.json", lambda d: d["processes"][0]["clocks_after"].update(output="x"),
             "clock snapshot"),
            ("provenance.json", lambda d: d["sha256"].pop("wide.ptx"), "hash missing"),
            ("provenance.json", lambda d: d["protocol"].update(restarts=3), "protocol differs"),
            ("lock.json", lambda d: d["ptx_rounds"].update({"1024": 4096}), "locked ptx"),
            ("lock.json", lambda d: d["sha256"].update(host="1" * 64), "hashes differ"),
        )
        collect(self.out, "e09b")
        for name, change, needle in cases:
            with self.subTest(needle=needle):
                original = (self.out / name).read_text()
                self.assert_invalid(self.rewrite(name, change), needle)
                (self.out / name).write_text(original)

    def test_lock_that_is_not_an_object(self):
        collect(self.out, "e09b")
        (self.out / "lock.json").write_text("null")
        self.assert_invalid(S.analyze(self.out), "lock.json: not a JSON object")

    def test_changed_file_fails_its_recorded_hash(self):
        collect(self.out, "e09b")
        with open(self.out / "restart1.csv", "a") as csv:
            csv.write("\n")
        self.assert_invalid(S.analyze(self.out), "changed since")

    def test_missing_or_failing_gate(self):
        for bad in (lambda log: log.remove("host: uuid_match=1"),
                    lambda log: log.remove("host: wrong_seed_rejected side=ptx"),
                    lambda log: log.append("host: output mismatch"),
                    lambda log: log.append("host: bad input line"),
                    lambda log: log.__setitem__(1, LOG[1].replace("ptx_family=2", "ptx_family=0"))):
            result = self.analyze(edit_log=lambda name, log: name == "restart3" and bad(log))
            self.assert_invalid(result, "restart3")

    def test_row_off_schedule(self):
        def edit(name, row):
            if name == "restart0" and row["block"] == 5:
                row["ready"] = row["elapsed"] - 1

        self.assert_invalid(self.analyze(edit=edit), "inconsistent ready_ns")

    def test_lock_is_recomputed_from_the_pilot_timing(self):
        def edit(name, row):
            if name == "pilot" and row["block"] >= P.CALIBRATION_LABEL:
                row["elapsed"] = row["ready"] = 2 * SOLO

        self.assert_invalid(self.analyze(edit=edit), "locked gfx rounds differ")

    def test_replay_mismatch(self):
        with mock.patch.object(S, "verify", lambda requests: [False] * len(requests)):
            self.assert_invalid(self.analyze(), "differ from the replay")

    def test_empty_directory(self):
        result = S.analyze(self.out)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertNotIn(str(self.out), json.dumps(result))


def chain(x, rounds):
    for _ in range(rounds):
        x = (((x ^ (x >> 16)) * 1664525) + 1013904223) & 0xffffffff
    return x


class Replay(unittest.TestCase):
    """The real replay.cpp against words computed here as the shader and kernel define them."""

    def test_accepts_exact_words_and_rejects_any_wrong_one(self):
        rows = []
        for width, arm in ((64, "dual_gp"), (256, "gfx"), (64, "ptx")):
            seed, words = 0xfffffff0, []
            if arm != "ptx":
                words += [chain((seed ^ 0x80000000) + i % width & 0xffffffff, 37)
                          ^ (i // width * 256 + i % width) for i in range(256)]
            if arm != "gfx":
                words += [chain(seed + i & 0xffffffff, 53) ^ i for i in range(256)]
            rows.append({"arm": arm, "seed": seed, "width": width, "gfx_rounds": 37,
                         "ptx_rounds": 53, "block": 2, "words": words})
        self.assertEqual(S.check_outputs({"restart0": rows}), [])
        for index in (0, 255, 256, 511):
            with self.subTest(index=index):
                words = list(rows[0]["words"])
                words[index] ^= 1
                found = S.check_outputs({"restart0": [dict(rows[0], words=words)]})
                self.assertEqual(len(found), 1)
        # the same words are wrong at another width, so width is part of the cache key
        self.assertTrue(S.check_outputs({"restart0": [rows[0], dict(rows[0], width=256)]}))


if __name__ == "__main__":
    unittest.main()
