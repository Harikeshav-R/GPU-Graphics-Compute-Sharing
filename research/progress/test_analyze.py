"""Falsification fixtures for analyze.py: python3 -m unittest test_analyze"""
import csv
import gzip
import itertools
import pathlib
import subprocess
import sys
import tempfile
import unittest

import analyze

SAMPLES = 5


def joined(values):
    return " ".join(map(str, values))


def table():
    """A complete valid study with short chains: {(restart, batch, arm): row}."""
    rows = {}
    keys = itertools.product(range(analyze.RESTARTS), range(analyze.BATCHES), analyze.ARMS)
    for seed, (restart, batch, arm) in enumerate(keys):
        count, has_gl, has_peer, has_delay = analyze.ARMS[arm]
        row = dict.fromkeys(analyze.FIELDS, "")
        row.update(restart=restart, batch=batch, arm=arm, seed=seed, host_ns=1000 + batch,
                   gl_ns=400_000 if has_gl else 0, cuda_ns=5000 if count else 0,
                   peer_ns=5000 if has_peer else 0, delay_ns=3000 if has_delay else 0,
                   c_done_ns=1000 if count else 0, g_done_ns=900 if has_gl else 0)
        for index in range(count):
            row[f"t{index}"] = joined(range(index * 500, index * 500 + SAMPLES * 1000, 1000))
            row[f"sm{index}"] = joined([index] * SAMPLES)
        rows[restart, batch, arm] = row
    return rows


def passing_table():
    """table() reshaped so that every restart qualifies and shows the dose signature."""
    rows = table()
    gaps = {"solo": 1000, "gc": 1000, "cg": 1000, "low": 200_000, "mid": 300_000,
            "high": 400_000}
    for (_, _, arm), row in rows.items():
        if arm in gaps:
            row["t0"] = joined([0, 1000, 2000, 3000, 3000 + gaps[arm]])
        elif arm == "streams":
            row["t0"] = row["t1"] = joined([0, 50_000, 150_000, 250_000, 300_000])
        elif arm == "process":
            row["t0"] = joined([0, 50_000, 60_000, 250_000, 600_000])
            row["t1"] = joined([0, 150_000, 160_000, 350_000, 600_000])
    return rows


class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = pathlib.Path(directory.name) / "samples.csv.gz"

    def write(self, rows):
        with gzip.open(self.path, "wt", encoding="ascii", newline="") as stream:
            writer = csv.DictWriter(stream, analyze.FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def load(self, rows):
        self.write(rows)
        return analyze.read_trials(self.path, SAMPLES)

    def test_thresholds_are_inclusive_and_sum_full_widths(self):
        times = [0, 24_999, 49_999, 149_998, 249_998, 749_998]
        metrics = analyze.score_series(times, [0, 0, 1, 1, 0, 0])
        self.assertEqual(metrics, {
            "span_ns": 749_998, "max_gap_ns": 500_000, "sm_changes": 2,
            "median_delta_ns": 99_999, "min_positive_delta_ns": 24_999,
            "gaps_ge_25us": 4, "gap_ns_ge_25us": 724_999,
            "gaps_ge_100us": 2, "gap_ns_ge_100us": 600_000,
            "gaps_ge_500us": 1, "gap_ns_ge_500us": 500_000,
        })

    def test_nested_spans_with_alternating_checkpoints_share_no_bin(self):
        outer = [0, 10, 200_010, 400_010, 600_000]
        inner = [100_000, 100_010, 300_010, 500_010]
        for pair in ((outer, inner), (inner, outer)):
            result = analyze.overlap(*pair)
            self.assertEqual(result["intersect_ns"], 400_010)
            self.assertEqual(result["full_bins"], 4)
            self.assertEqual(result["both_progress_bins"], 0)
            self.assertEqual(result["both_progress_fraction"], 0)

    def test_only_full_bins_count_shared_progress(self):
        first = [50_000, 90_000, 150_000, 250_000, 310_000]
        second = [50_000, 95_000, 160_000, 260_000, 320_000]
        result = analyze.overlap(first, second)
        self.assertEqual((result["full_bins"], result["both_progress_bins"]), (2, 2))
        disjoint = analyze.overlap([0, 250_000], [300_000, 600_000])
        self.assertEqual((disjoint["intersect_ns"], disjoint["full_bins"]), (0, 0))
        self.assertIsNone(disjoint["both_progress_fraction"])

    def test_accepts_tied_samples_from_relative_origin(self):
        rows = table()
        rows[0, 0, "solo"]["t0"] = joined([0, 0, 7, 7, 7])
        series = self.load(rows.values())[0, 0, "solo"]["series"][0]
        self.assertEqual((series["span_ns"], series["max_gap_ns"]), (7, 7))
        self.assertEqual((series["median_delta_ns"], series["min_positive_delta_ns"]), (0, 7))

    def test_rejects_incomplete_or_malformed_studies(self):
        solo, gl, process = (0, 0, "solo"), (0, 0, "gl"), (4, 11, "process")
        cases = (
            ("missing", solo, None, "missing trials"),
            ("seed", solo, {"seed": 1}, "duplicate seed"),
            ("nonmonotonic", process, {"t1": "500 1500 1499 3500 4500"}, "nonmonotonic"),
            ("constant timer", process, {"t1": "7 7 7 7 7"}, "zero-span"),
            ("unwritten time", solo, {"t0": f"0 1 2 3 {2**64 - 1}"}, "missing checkpoint time"),
            ("unwritten sm", process, {"sm1": f"1 1 {2**32 - 1} 1 1"}, "missing SM id"),
            ("short", solo, {"t0": "0 1 2 3"}, "expected 5 samples"),
            ("sm count", solo, {"sm0": "0 0 0 0"}, "expected 5 samples"),
            ("negative", solo, {"t0": "0 1 2 3 -4"}, "unsigned"),
            ("double space", solo, {"t0": "0 1  2 3 4"}, "unsigned"),
            ("origin", solo, {"t0": "1 2 3 4 5"}, "relative"),
            ("stray peer", solo, {"t1": "0 1 2 3 4"}, "must be empty"),
            ("stray chain", gl, {"t0": "0 1 2 3 4"}, "must be empty"),
            ("absent peer", process, {"t1": "", "sm1": ""}, "unsigned"),
            ("stray gl", solo, {"gl_ns": 1}, "gl_ns must be 0"),
            ("no event", solo, {"cuda_ns": 0}, "cuda_ns must be positive"),
            ("no receipt", solo, {"c_done_ns": 0}, "c_done_ns must be positive"),
            ("stray receipt", solo, {"g_done_ns": 1}, "g_done_ns must be 0"),
            ("late receipt", gl, {"g_done_ns": 1001}, "g_done_ns exceeds host_ns"),
            ("batch", solo, {"batch": 12}, "out of range"),
            ("arm", solo, {"arm": "async"}, "unknown arm"),
        )
        for name, key, change, message in cases:
            with self.subTest(name):
                rows = table()
                if change is None:
                    del rows[key]
                else:
                    rows[key].update(change)
                with self.assertRaisesRegex(ValueError, message):
                    self.load(rows.values())
        with self.subTest("duplicate"):
            rows = list(table().values())
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                self.load(rows + [dict(rows[0], seed=10_000)])

    def test_contrasts_pair_restarts_and_exclude_warmups(self):
        rows = table()
        for (restart, _, arm), row in rows.items():
            if arm == "high":
                end = 200_000 + restart * 1000
                row["t0"] = joined([0, 1000, end, end + 1000, end + 2000])
        result = analyze.report(self.load(rows.values()))
        self.assertEqual(result["counts"],
                         {"rows": 540, "warmup_rows": 90, "measured_rows": 450})
        # Batches 2..11 only; including warm-ups would give 1005.5.
        self.assertEqual(result["arms"]["solo"][0]["host_ns"], 1006.5)
        for restart in range(analyze.RESTARTS):
            gap = 199_000 + restart * 1000
            paired = result["high_contrasts"][restart]
            for other in ("solo", "mid", "low"):
                self.assertEqual(paired[f"high_minus_{other}"]["gap_ns_ge_100us"], gap)
            self.assertEqual(paired["over_gl_solo_gl_ns"]["high_max_gap_ns"], gap / 400_000)
        self.assertEqual(len(result["arms"]["streams"][0]["series"]), 2)
        self.assertEqual(result["arms"]["gl"][0]["series"], [])

    def test_bracketing_is_inclusive_counted_and_not_filtered(self):
        rows = table()
        span = 300_000
        for (restart, batch, arm), row in rows.items():
            if arm == "high":
                row.update(t0=joined([0, 1000, 2000, 3000, span]), delay_ns=150_000,
                           host_ns=span + 50_000, c_done_ns=span + 50_000,
                           g_done_ns=span - 100_000)
                if batch == 2:  # CUDA not early enough, by 1 ns.
                    row.update(c_done_ns=span + 50_001, host_ns=span + 50_001)
                if batch == 3:  # GL receipt too late, by 1 ns.
                    row.update(g_done_ns=span - 99_999)
        result = analyze.report(self.load(rows.values()))
        high = result["arms"]["high"][0]
        self.assertEqual((high["nominally_bracketed"], high["n"]), (8, 10))
        self.assertEqual(result["arms"]["low"][0]["nominally_bracketed"], 0)
        self.assertNotIn("nominally_bracketed", result["arms"]["gc"][0])

    def test_restart_flags_apply_strict_criteria_to_each_restart(self):
        rows = passing_table()
        short = joined(range(0, SAMPLES * 1000, 1000))  # No full 100 us bin.
        # One uncovered measured pair disqualifies, although the median fraction stays 1.
        rows[0, 2, "streams"].update(t0=short, t1=short)
        # An uncovered warm-up pair does not count.
        rows[2, 0, "streams"].update(t0=short, t1=short)
        for batch in range(analyze.BATCHES):
            rows[1, batch, "solo"]["t0"] = joined(range(0, 125_000, 25_000))
            rows[2, batch, "solo"]["t0"] = joined(range(0, 4 * 24_999 + 1, 24_999))
            rows[3, batch, "mid"]["t0"] = rows[3, batch, "high"]["t0"]
            rows[4, batch, "cg"]["t0"] = rows[4, batch, "high"]["t0"]
        result = analyze.report(self.load(rows.values()))
        overlap = result["arms"]["streams"][0]["overlap"]
        self.assertEqual((overlap["uncovered_pairs"], overlap["both_progress_fraction"]), (1, 1))
        flags = result["restart_flags"]
        self.assertEqual([flags[r]["calibration_qualified"] for r in range(analyze.RESTARTS)],
                         [False, True, True, True, True])
        self.assertEqual([flags[r]["dose_signature"] for r in range(analyze.RESTARTS)],
                         [True, False, True, False, False])

    def test_truncated_gzip_is_rejected_after_complete_rows(self):
        self.write(table().values())
        # Only the trailer is missing, so every row still parses.
        self.path.write_bytes(self.path.read_bytes()[:-8])
        with self.assertRaises(EOFError):
            analyze.read_trials(self.path, SAMPLES)

    def test_cli_fails_on_truncated_gzip(self):
        # No rows: the CLI would reject short fixture chains before reaching the truncation.
        self.write([])
        self.path.write_bytes(self.path.read_bytes()[:-8])
        script = pathlib.Path(analyze.__file__)
        result = subprocess.run([sys.executable, str(script), str(self.path)],
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("analyze.py: "), result.stderr)
        self.assertIn("end-of-stream", result.stderr)


if __name__ == "__main__":
    unittest.main()
