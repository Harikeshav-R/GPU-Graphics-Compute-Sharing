"""Synthetic collections for analyze.py. Run from research/domain: python3 -m unittest test_analyze"""
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import analyze as S
import run as D

M32 = 0xffffffff
TICKS_PER_STEP = 10
SOLO = 128 * 8192 * TICKS_PER_STEP  # ticks of one chain, at 1 tick per ns
COMPUTE_3 = ("base", "compute")


def clock_words(lanes, rng, start=7 << 32):
    """Records whose tick deltas are proportional to the chunk lengths they encode."""
    words = [0] * lanes
    t, length = start, 0
    for i in range(257):
        low = t & M32
        if i % 2 == 0:
            length = 2048 + rng.randrange(4096)
            x = (length - 2048) ^ low
        else:
            length = 8192 - length
            x = rng.randrange(1 << 32)
        words += [low, t >> 32, x]
        t += TICKS_PER_STEP * length
    return words


def elapsed_ns(arm, compresses=True):
    if arm in ("gfx", "ptx"):
        return SOLO + 10000
    if arm in ("gp", "pg") or not compresses:
        return 2 * SOLO + 20000
    return SOLO + 20000


def log_lines(mode, route):
    module = S.MODULE[mode]
    if route == "native":
        backend = ("host: backend=native context=primary stream_flags=0x1 cuda_driver=12020 "
                   "module=%s.ptx function=chain output=mapped_pinned_host wait=poll" % module)
    else:
        backend = ("host: backend=embedded launch=VK_NV_cuda_kernel_launch module=%s.ptx "
                   "function=chain output=host_coherent wait=fence" % module)
    family, index = {"compute": (2, "0"), "same": (0, "0"), "second": (0, "1"),
                     "native": (2, "native")}[route]
    return ["host: mode=%s route=%s" % (mode, route), "host: uuid_match=1",
            "host: chosen gfx_family=0 gfx_index=0 ptx_family=%d ptx_index=%s priority=1.0"
            % (family, index), backend, "host: wrong_seed_rejected side=gfx",
            "host: wrong_seed_rejected side=ptx"]


def collect(out, study, edit=None, edit_log=None):
    """Write a complete collection; edit(process, row) may change a row before it is written,
    edit_log(process, lines) a process's stderr."""
    rng = random.Random(1)
    snapshot = {"exit": 0, "output": "header\n" + ",".join(["x"] * (S.CLOCK_FIELDS - 1)
                                                         + ["Disabled"])}
    order = D.process_order(study)
    processes = []
    for process in order:
        restart, mode, route = process
        name = D.process_name(*process)
        lines = [S.A.HEADER]
        log, now = log_lines(mode, route), 0
        for block, arm, seed in D.schedule(restart):
            active = [n > 0 for n in S.A.CHECKED[arm]]
            row = {"elapsed": elapsed_ns(arm), "skew": 1000 if arm.startswith("dual") else 0,
                   "block": block, "arm": arm, "words": []}
            for side, on, n in zip(S.SIDES, active, D.WORDS[mode]):
                if on:
                    lanes = n - 3 * S.CLOCK_RECORDS
                    row[side] = (clock_words(lanes, rng) if mode == "clock"
                                 else [rng.randrange(1 << 32) for _ in range(n)])
            if edit:
                edit(process, row)
            for side, on in zip(S.SIDES, active):
                if on:
                    row["words"] += row[side]
            checked = [n * on for n, on in zip(D.CHECKED[mode], active)]
            lines.append("%d,%s,%d,%d,%d,%d,%d,%d,%d,%s" % (
                block, arm, seed, D.ROUNDS[mode], D.ROUNDS[mode], row["elapsed"], row["skew"],
                checked[0], checked[1], ":".join(map(str, row["words"]))))
            if study == "e06b" and mode == "clock":
                log.append("bracket %d %d" % (now, now + row["elapsed"]))
                now += row["elapsed"] + 1000
        if edit_log:
            edit_log(process, log)
        record = {"name": name, "mode": mode, "route": route, "restart": restart,
                  "argv": ["./host", mode, route], "exit": 0, "rows": len(lines) - 1,
                  "clocks_before": snapshot, "clocks_after": snapshot}
        (out / name).parent.mkdir(exist_ok=True)
        for suffix, text in (("csv", lines), ("stderr", log)):
            data = ("\n".join(text) + "\n").encode()
            (out / (name + "." + suffix)).write_bytes(data)
            record[suffix + "_sha256"] = hashlib.sha256(data).hexdigest()
        processes.append(record)
    protocol = {"master_seed": S.A.MASTER_SEED, "restarts": D.RESTARTS, "blocks": D.BLOCKS,
                "warmup_blocks": D.WARMUP_BLOCKS,
                "rounds": {m: D.ROUNDS[m] for m, _ in D.STUDIES[study]},
                "conditions": D.STUDIES[study], "order": [D.process_name(*p) for p in order]}
    (out / "provenance.json").write_text(json.dumps(
        {"study": study, "sha256": {n: "0" * 64 for n in D.REQUIRED + S.SOURCES},
         "protocol": protocol}))
    (out / "status.json").write_text(json.dumps(
        {"study": study, "complete": True, "error": None, "processes": processes}))


class Study(unittest.TestCase):
    """Analysis of synthetic collections; output words are not replayed here (see Replay)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        patch = mock.patch.object(S, "verify", lambda requests: [True] * len(requests))
        patch.start()
        self.addCleanup(patch.stop)

    def run_study(self, study, edit=None):
        collect(self.out, study, edit)
        return S.analyze(self.out)

    def test_joint_progress_candidate(self):
        result = self.run_study("e06")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["verdict"], S.JOINT, result["why"])
        restart = result["clock"]["clock-compute"]["restarts"][0]
        self.assertGreaterEqual(restart["bins"]["dual_gp"]["fraction"], 0.8)
        self.assertEqual(restart["bins"]["gp"]["joint"], 0)
        self.assertGreater(restart["sides"]["gfx"]["median_r"], 0.99)

    def test_no_compression_is_not_established(self):
        def edit(process, row):
            if process[1] == "clock" and row["arm"].startswith("dual"):
                row["elapsed"] = elapsed_ns(row["arm"], compresses=False)

        result = self.run_study("e06", edit)
        self.assertEqual(result["verdict"], S.NOT_ESTABLISHED)
        self.assertEqual(result["conditions"]["clock-compute"]["verdict"], S.NOT_MET)

    def test_instrumentation_slowdown_is_not_established(self):
        def edit(process, row):
            if process[1] == "base":
                row["elapsed"] //= 2

        result = self.run_study("e06", edit)
        self.assertEqual(result["verdict"], S.NOT_ESTABLISHED)

    def test_stalled_clock_invalidates_route(self):
        def edit(process, row):
            if process == (1, "clock", "compute") and row["arm"] == "gp" and row["block"] == 0:
                row["ptx"][32 + 3] = row["ptx"][32]  # record 1 repeats record 0's clock
                row["ptx"][32 + 4] = row["ptx"][33]

        result = self.run_study("e06", edit)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertFalse(result["clock"]["clock-compute"]["valid"])
        self.assertTrue(result["clock"]["clock-native"]["valid"])

    def test_ticks_beyond_assumed_rate_are_impossible(self):
        def edit(process, row):
            if process == (0, "clock", "compute") and row["arm"] == "dual_gp" and row["block"] == 3:
                row["elapsed"] = SOLO // 2

        result = self.run_study("e06", edit)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertIn("impossible", result["clock"]["clock-compute"]["reasons"][0])

    def test_skew_gate(self):
        def edit(process, row):
            if process == (2, "clock", "compute") and row["arm"] == "dual_pg" and row["block"] < 4:
                row["skew"] = SOLO // 5

        result = self.run_study("e06", edit)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertEqual(result["conditions"]["clock-compute"]["verdict"], S.INCONCLUSIVE)

    def test_clock_routes_are_judged_separately(self):
        def edit(process, row):
            if process[2] == "same" and row["arm"].startswith("dual"):
                row["elapsed"] = elapsed_ns(row["arm"], compresses=False)
            if process == (1, "clock", "second") and row["arm"] == "pg" and row["block"] == 0:
                row["gfx"][1 + 3] = row["gfx"][1]
                row["gfx"][1 + 4] = row["gfx"][2]

        result = self.run_study("e06b", edit)
        self.assertEqual(result["reasons"], [])
        self.assertEqual({n: r["verdict"] for n, r in result["routes"].items()},
                         {"clock-compute": S.JOINT, "clock-same": S.NOT_ESTABLISHED,
                          "clock-second": S.INCONCLUSIVE, "clock-native": S.JOINT})
        bins = result["routes"]["clock-compute"]["clock"]["restarts"][0]["bins"]["dual_gp"]
        self.assertEqual(bins["full"], 30)  # five 2 ms bins in each of six rows

    def test_side_shorter_than_the_row_by_a_bin_is_reported_blind(self):
        def edit(process, row):
            if process[2] == "compute" and row["arm"].startswith("dual"):
                row["elapsed"] = SOLO + 2500000

        route = self.run_study("e06b", edit)["routes"]["clock-compute"]
        self.assertEqual(route["verdict"], S.NOT_ESTABLISHED)
        side = route["intervals"]["dual_pg"]["ptx"]
        self.assertEqual((side["rows"], side["rows_H_ge_2ms"]), (24, 24))
        width = SOLO + 2500000 - (SOLO + 10000) / 1.05 + 4000
        self.assertAlmostEqual(side["min_H_ns"], width, delta=1)
        self.assertAlmostEqual(side["max_H_ns"], width, delta=1)

    def test_brackets_must_match_rows(self):
        def edit_log(process, log):
            if process == (0, "clock", "same"):
                log.pop()
            elif process == (0, "clock", "second"):
                start, end = map(int, log[-1].split()[1:])
                log[-1] = "bracket %d %d" % (start, end + 1)
            elif process == (0, "clock", "native"):
                log[-1] = "bracket 0 " + str(elapsed_ns("gfx"))

        collect(self.out, "e06b", edit_log=edit_log)
        for fragment in ("clock-same: need one bracket line per row", "duration differs",
                         "out of order"):
            self.assert_global_failure(fragment)

    def test_route_comparison_eligibility(self):
        def edit(process, row):
            if process[2] == "same" and row["arm"] == "ptx":
                row["elapsed"] = SOLO * 12 // 10

        result = self.run_study("e07", edit)
        compared = result["comparison_with_base_compute"]
        self.assertFalse(compared["base-same"]["comparison_eligible"])
        self.assertTrue(compared["base-second"]["comparison_eligible"])

    def test_ratio_of_ratios(self):
        def edit(process, row):
            if process[1] == "heavy" and row["arm"].startswith("dual"):
                row["elapsed"] = 2 * (SOLO + 20000)

        result = self.run_study("e08", edit)
        self.assertEqual(result["conditions"]["heavy-compute"]["verdict"], S.NOT_MET)
        self.assertEqual(result["conditions"]["wide-compute"]["verdict"], S.COMPRESSION)
        self.assertAlmostEqual(
            result["ratio_of_ratios"]["native"][0]["C_heavy_over_C_wide"], 2.0, places=2)

    def assert_global_failure(self, fragment):
        result = S.analyze(self.out)
        self.assertEqual(result["verdict"], S.INCONCLUSIVE)
        self.assertNotIn("conditions", result)
        self.assertIn(fragment, "\n".join(result["reasons"]))

    def test_mig_state_command_and_source_hashes_are_required(self):
        collect(self.out, "e07")
        path = self.out / "status.json"
        status = json.loads(path.read_text())
        status["processes"][1]["argv"][0] = "/elsewhere/host"
        snapshot = status["processes"][2]["clocks_after"]
        snapshot["output"] = snapshot["output"].replace("Disabled", "[N/A]")
        path.write_text(json.dumps(status))
        path = self.out / "provenance.json"
        provenance = json.loads(path.read_text())
        del provenance["sha256"]["../queue/kernel.cu"]
        path.write_text(json.dumps(provenance))
        for fragment in ("wrong host command", "incomplete clock snapshot",
                         "source hash missing: ../queue/kernel.cu"):
            self.assert_global_failure(fragment)

    def test_word_outside_uint32_is_rejected_before_replay(self):
        def edit(process, row):
            if process == (0, "base", "same") and row["arm"] == "gfx":
                row["gfx"] = [1 << 32]

        collect(self.out, "e07", edit)
        with mock.patch.object(S, "verify", lambda requests: self.assertFalse(
                any(str(1 << 32) in r.split() for r in requests)) or [True] * len(requests)):
            self.assert_global_failure("word outside uint32")

    def test_changed_file_is_global_failure(self):
        collect(self.out, "e07")
        with open(self.out / "restart1/base-same.csv", "a") as f:
            f.write("\n")
        self.assert_global_failure("changed since")

    def test_missing_gate_and_protocol_change_are_global_failures(self):
        collect(self.out, "e07")
        path = self.out / "status.json"
        status = json.loads(path.read_text())
        log = self.out / "restart0/base-second.stderr"
        log.write_text(log.read_text().replace("ptx_index=1", "ptx_index=0"))
        record = next(p for p in status["processes"] if p["name"] == "restart0/base-second")
        record["stderr_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
        path.write_text(json.dumps(status))
        provenance = json.loads((self.out / "provenance.json").read_text())
        provenance["protocol"]["blocks"] = 6
        (self.out / "provenance.json").write_text(json.dumps(provenance))
        self.assert_global_failure("queue choice")
        self.assert_global_failure("protocol differs")


def chain(x, rounds):
    for _ in range(rounds):
        x = ((x ^ (x >> 16)) * 1664525 + 1013904223) & M32
    return x


class Replay(unittest.TestCase):
    """replay.cpp against a Python reference."""

    def check(self, kind, rounds, seed, lanes, words):
        def request(w):
            return "%d %d %d %d %d %s" % (kind, rounds, seed, lanes, len(w),
                                          " ".join(map(str, w)))

        bad = list(words)
        bad[-1] ^= 1
        self.assertEqual(S.verify([request(words), request(bad)]), [True, False])

    def test_chains(self):
        seed = M32 - 1  # lane seeds wrap
        self.check(0, 777, seed, 3, [chain((seed + i) & M32, 777) for i in range(3)])
        self.check(1, 33, seed, 4, [chain((seed + i) & M32, 33) ^ i for i in range(4)])

    def test_clock_follows_lane0(self):
        rng = random.Random(2)
        x = [5, 6]
        records, length = [], 0
        for i in range(257):
            low = rng.randrange(1 << 32)
            records += [low, 1, x[0]]
            if i == 256:
                break
            length = 8192 - length if i % 2 else 2048 + ((x[0] ^ low) & 4095)
            x = [chain(v ^ low, length) for v in x]
        self.check(2, 0, 5, 2, x + records)


if __name__ == "__main__":
    unittest.main()
