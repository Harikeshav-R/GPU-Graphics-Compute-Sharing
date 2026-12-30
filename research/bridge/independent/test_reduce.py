#!/usr/bin/env python3
"""python3 -B -m unittest test_reduce (from this directory). Synthetic OUT, 16 rounds."""
import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import reduce as R

R.ROUNDS = 16
CLOCK = {"exit": 0, "output": "timestamp, name, driver_version, pstate, sm, mem, power, temp, mig\n"
                              "t, gpu, 1, P0, 1, 1, 1, 1, Disabled"}
SERIAL = {"gfx": 100, "ptx": 100, "gp": 200, "pg": 200, "dual_gp": 200, "dual_pg": 200}
COMPRESSED = dict(SERIAL, dual_gp=110, dual_pg=110)


def step(x):
    return ((x ^ x >> 16) * 1664525 + 1013904223) & 0xFFFFFFFF


def chain(start):
    words = []
    for i in range(32):
        x = (start + i) & 0xFFFFFFFF
        for _ in range(R.ROUNDS):
            x = step(x)
        words.append(x)
    return words


def stderr(gfx, route):
    lines = [f"host: mode=base route={route}", f"bridge: gfx={gfx} route={route}",
             "host: uuid_match=1",
             f"host: chosen gfx_family=0 gfx_index=0 ptx_family=2 "
             f"ptx_index={'native' if route == 'native' else 0} priority=1.0",
             f"host: backend={'native' if route == 'native' else 'embedded'} module=base.ptx"]
    if gfx == "gl":
        lines += ["bridge: egl_uuid_match=1 gl_uuid_match=1",
                  'bridge: gl_vendor="NVIDIA Corporation" gl_renderer="r" gl_version="v"']
    lines += ["host: wrong_seed_rejected side=gfx", "host: wrong_seed_rejected side=ptx"]
    return "\n".join(lines) + "\n"


def make_out(out):
    status = {"experiment": "e11", "complete": True, "error": None, "processes": []}
    for n, (name, cell, gfx, route, restart, position) in enumerate(R.process_plan()):
        times = COMPRESSED if cell in "AC" else SERIAL
        table = [",".join(R.HEADER)]
        for block, arm, seed in R.schedule(restart):
            sides = R.active_sides(arm)
            words = [w for s in sides for w in chain(R.side_seed(seed, s))[:R.LANES[s]]]
            table.append(",".join(map(str, [
                block, arm, seed, R.ROUNDS, R.ROUNDS, times[arm], int(arm in R.DUALS),
                int(0 in sides), 32 * (1 in sides), ":".join(map(str, words))])))
        base = out / name
        base.parent.mkdir(exist_ok=True)
        Path(f"{base}.csv").write_text("\n".join(table) + "\n")
        Path(f"{base}.stderr").write_text(stderr(gfx, route))
        status["processes"].append({
            "name": name, "cell": cell, "gfx": gfx, "route": route, "restart": restart,
            "position": position, "argv": ["./host", "base", route, gfx], "exit": 0, "rows": 48,
            "launched_utc": f"{n:03}a", "ended_utc": f"{n:03}b",
            "clocks_before": CLOCK, "clocks_after": CLOCK,
            "csv_sha256": R.sha(f"{base}.csv"), "stderr_sha256": R.sha(f"{base}.stderr")})
    protocol = {"master_seed": 42, "mode": "base", "restarts": 4, "blocks": 8, "warmup_blocks": 2,
                "rounds": R.ROUNDS, "cells": R.CELLS, "order": [p[0] for p in R.process_plan()]}
    (out / "status.json").write_text(json.dumps(status))
    (out / "provenance.json").write_text(json.dumps(
        {"experiment": "e11", "protocol": protocol, "sha256": {"host": hashlib.sha256().hexdigest()}}))


class Raw(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        make_out(self.out)

    def edit(self, row, column, value, name="restart1/gl-native"):
        """Change one CSV field and keep the recorded file hash consistent."""
        path = self.out / f"{name}.csv"
        lines = path.read_text().splitlines()
        if row is None:
            lines.pop()
        else:
            fields = lines[row].split(",")
            index = R.HEADER.index(column)
            fields[index] = str(value(fields[index]))
            lines[row] = ",".join(fields)
        path.write_text("\n".join(lines) + "\n")
        status = json.loads((self.out / "status.json").read_text())
        next(p for p in status["processes"] if p["name"] == name)["csv_sha256"] = R.sha(path)
        (self.out / "status.json").write_text(json.dumps(status))

    def rejected(self, fragment):
        result = R.analyze(self.out)
        self.assertEqual(result["verdict"], R.INCONCLUSIVE)
        self.assertNotIn("cells", result)
        self.assertTrue(any(fragment in p for p in result["problems"]), result["problems"])

    def test_clean_run_replays_every_word(self):
        result = R.analyze(self.out)
        self.assertEqual(result["problems"], [])
        # per process and block: gfx side in 5 arms, ptx side (32 words) in 5 arms
        self.assertEqual(result["words_replayed"], 16 * 8 * 5 * 33)
        self.assertEqual(result["verdict"], "Contrast transfers")

    def test_wrong_word(self):
        self.edit(3, "words", lambda w: ":".join([str(int(w.split(":")[0]) ^ 1), *w.split(":")[1:]]))
        self.rejected("replay differs")

    def test_wrong_seed(self):
        self.edit(3, "seed", lambda s: int(s) ^ 1)
        self.rejected("schedule/seed mismatch")

    def test_missing_row(self):
        self.edit(None, None, None)
        self.rejected("47 rows")

    def test_missing_process(self):
        (self.out / "restart3/vk-native.csv").unlink()
        self.rejected("restart3/vk-native: missing")

    def test_evidence_chain(self):
        """Staged sources, build record, on-node digests and E07's PTX must all agree."""
        source, job = self.out.parent / f"{self.out.name}-src", self.out.parent / f"{self.out.name}-job"
        for directory in (source, job):
            self.addCleanup(shutil.rmtree, directory, True)
        built = ("host", "base.ptx", "base.vert.spv", "base.frag.spv")
        staged = (R.E07_PTX, "domain/base.vert.spv", "domain/base.frag.spv", "bridge/run.py")
        for rel in (*(f"bridge/{n}" for n in built), *staged):
            (source / rel).parent.mkdir(parents=True, exist_ok=True)
            (source / rel).write_text(Path(rel).name)
        job.mkdir()
        digest = {n: R.sha(source / "bridge" / n) for n in (*built, "run.py")}
        (job / "build.sha256").write_text("".join(f"{digest[n]}  {n}\n" for n in built))
        (job / "manifest.sha256").write_text("".join(f"{R.sha(source / r)}  {r}\n" for r in staged[1:]))
        for name in ("run.stdout", "run.stderr"):
            (job / name).write_text(name)
        provenance = json.loads((self.out / "provenance.json").read_text())
        provenance["sha256"] = {**digest, **{f"../domain/base.{s}.spv": digest[f"base.{s}.spv"]
                                             for s in ("vert", "frag")}}
        (self.out / "provenance.json").write_text(json.dumps(provenance))
        log = [f"{R.sha(p)}  out/{p.relative_to(self.out).as_posix()}"
               for p in self.out.rglob("*") if p.is_file()]
        log += [f"{R.sha(job / n)}  {n}" for n in ("run.stdout", "run.stderr")]
        (job / "job.log").write_text("\n".join(log + ["run.py exit: 0"]) + "\n")

        def problems():
            return R.analyze(self.out, job, source)["problems"]

        self.assertEqual(problems(), [])
        (source / "bridge/run.py").write_text("edited")
        self.assertEqual(problems(), ["manifest mismatch: bridge/run.py"])
        (source / "bridge/run.py").write_text("run.py")
        (source / R.E07_PTX).write_text("other")
        self.assertEqual(problems(), ["base.ptx differs from E07's"])
        (source / R.E07_PTX).write_text("base.ptx")
        status = self.out / "status.json"
        status.write_text(status.read_text() + " ")
        self.assertEqual(problems(), ["job.log digest mismatch: out/status.json"])

    def test_gl_context_gate(self):
        path = self.out / "restart0/gl-compute.stderr"
        path.write_text(path.read_text().replace("gl_uuid_match=1", "gl_uuid_match=0"))
        self.rejected("egl_uuid_match")


def restarts(times, **solo):
    rows = [{"block": b, "arm": a, "elapsed": t, "skew": 1 if a in R.DUALS else 0}
            for b in range(8) for a, t in {**times, **solo}.items()]
    return [R.timing(rows, [], "x") for _ in range(4)]


class Decision(unittest.TestCase):
    def setUp(self):
        self.cells = {"A": restarts(COMPRESSED), "B": restarts(SERIAL),
                      "C": restarts(COMPRESSED), "D": restarts(SERIAL)}

    def verdict(self, **changes):
        return R.decide({**copy.deepcopy(self.cells), **changes})[2]

    def test_threshold_is_inclusive(self):
        at = dict(SERIAL, dual_gp=160, dual_pg=160)
        above = dict(SERIAL, dual_gp=161, dual_pg=161)
        self.assertEqual(R.cell_label(restarts(at)), R.CANDIDATE)
        self.assertEqual(R.cell_label(restarts(above)), R.NOT_MET)

    def test_controls_and_outcomes(self):
        self.assertEqual(self.verdict(), "Contrast transfers")
        self.assertEqual(self.verdict(C=restarts(SERIAL)), "No transfer under test")
        self.assertEqual(self.verdict(D=restarts(COMPRESSED)), "Native GL candidate: follow-up required")
        self.assertEqual(self.verdict(C=restarts(SERIAL)[:2] + restarts(COMPRESSED)[:2]), "Unresolved")
        self.assertEqual(self.verdict(A=restarts(SERIAL)), R.INCONCLUSIVE)
        self.assertEqual(self.verdict(B=restarts(COMPRESSED)), R.INCONCLUSIVE)

    def test_validity_and_comparability(self):
        slow = {a: t * 2 for a, t in COMPRESSED.items()}
        self.assertEqual(self.verdict(C=restarts(slow)), R.INCONCLUSIVE)
        drift = restarts(dict(SERIAL), gfx=112, ptx=112)
        self.assertEqual(self.verdict(D=drift), R.INCONCLUSIVE)
        unbalanced = restarts(dict(SERIAL), ptx=151)
        self.assertEqual(R.cell_label(unbalanced), R.INCONCLUSIVE)
        skewed = [{**t, "skew_ok": False} for t in restarts(SERIAL)]
        self.assertEqual(self.verdict(D=skewed), R.INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main()
