#!/usr/bin/env python3
"""python3 -B -m unittest test_reduce (from this directory). Synthetic OUT, 16 rounds."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import reduce as R

E = R.E
E.ROUNDS = 16
CLOCK = {"exit": 0, "output": "timestamp, name, driver_version, pstate, sm, mem, power, temp, mig\n"
                              "t, gpu, 1, P0, 1, 1, 1, 1, Disabled"}
SERIAL = {"gfx": 100, "ptx": 100, "gp": 200, "pg": 200, "dual_gp": 200, "dual_pg": 200}
COMPRESSED = dict(SERIAL, dual_gp=110, dual_pg=110)
REVISION = "325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6"


def chain(start):
    words = []
    for i in range(32):
        x = (start + i) & 0xFFFFFFFF
        for _ in range(E.ROUNDS):
            x = ((x ^ x >> 16) * 1664525 + 1013904223) & 0xFFFFFFFF
        words.append(x)
    return words


def stderr(cell):
    devices, ptx_owner, idle_gl = R.CELLS[cell]
    lines = ["host: mode=base route=compute", "host: ext_revision=2 header_revision=2",
             "host: uuid_match=1", 'host: device="g" api=1.3.0 driver=1 loader=1.3.0',
             "host: cuda_cc=8.0 vk_compute_code=8.0", "host: features cudaKernelLaunch=1",
             "host: chosen gfx_family=0 gfx_index=0 ptx_family=2 ptx_index=0 priority=1.0",
             R.BACKEND]
    if devices == 2:
        lines.append("split: distinct_devices=1 identical_config=1")
    if idle_gl:
        lines += ["bridge: egl_uuid_match=1 gl_uuid_match=1",
                  'bridge: gl_vendor="NVIDIA Corporation" gl_renderer="r" gl_version="v"']
    lines += [f"split: cell={cell} devices={devices} gfx_owner=0 ptx_owner={ptx_owner} "
              f"idle_gl={idle_gl}",
              "host: wrong_seed_rejected side=gfx", "host: wrong_seed_rejected side=ptx"]
    return "\n".join(lines) + "\n"


def make_out(out, compressed="ABCD"):
    status = {"experiment": "e12", "complete": True, "error": None, "processes": []}
    for n, (name, cell, restart, position) in enumerate(R.process_plan()):
        times = COMPRESSED if cell in compressed else SERIAL
        table = [",".join(E.HEADER)]
        for block, arm, seed in E.schedule(restart):
            sides = E.active_sides(arm)
            words = [w for s in sides for w in chain(E.side_seed(seed, s))[:E.LANES[s]]]
            table.append(",".join(map(str, [
                block, arm, seed, E.ROUNDS, E.ROUNDS, times[arm], int(arm in E.DUALS),
                int(0 in sides), 32 * (1 in sides), ":".join(map(str, words))])))
        base = out / name
        base.parent.mkdir(exist_ok=True)
        Path(f"{base}.csv").write_text("\n".join(table) + "\n")
        Path(f"{base}.stderr").write_text(stderr(cell))
        status["processes"].append({
            "name": name, "cell": cell, "restart": restart, "position": position,
            "argv": ["./host", cell], "exit": 0, "rows": 48,
            "launched_utc": f"{n:03}a", "ended_utc": f"{n:03}b",
            "clocks_before": CLOCK, "clocks_after": CLOCK,
            "csv_sha256": E.sha(f"{base}.csv"), "stderr_sha256": E.sha(f"{base}.stderr")})
    protocol = {"master_seed": 42, "mode": "base", "restarts": 4, "blocks": 8, "warmup_blocks": 2,
                "rounds": E.ROUNDS, "cells": list(R.CELLS),
                "order": [p[0] for p in R.process_plan()]}
    (out / "status.json").write_text(json.dumps(status))
    (out / "provenance.json").write_text(json.dumps(
        {"experiment": "e12", "revision": REVISION, "protocol": protocol,
         "sha256": {"host": hashlib.sha256().hexdigest()}}))


class Raw(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        make_out(self.out)

    def update(self, name, suffix, text):
        """Replace one output file and keep the recorded file hash consistent."""
        path = self.out / f"{name}.{suffix}"
        path.write_text(text)
        status = json.loads((self.out / "status.json").read_text())
        next(p for p in status["processes"] if p["name"] == name)[f"{suffix}_sha256"] = E.sha(path)
        (self.out / "status.json").write_text(json.dumps(status))

    def edit(self, column, value, name="restart1/B"):
        lines = (self.out / f"{name}.csv").read_text().splitlines()
        fields = lines[3].split(",")
        index = E.HEADER.index(column)
        fields[index] = str(value(fields[index]))
        lines[3] = ",".join(fields)
        self.update(name, "csv", "\n".join(lines) + "\n")

    def replace(self, name, old, new):
        self.update(name, "stderr", (self.out / f"{name}.stderr").read_text().replace(old, new))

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
        self.assertEqual(result["verdict"], R.RETAINED)

    def test_wrong_word(self):
        self.edit("words", lambda w: ":".join([str(int(w.split(":")[0]) ^ 1), *w.split(":")[1:]]))
        self.rejected("replay differs")

    def test_wrong_seed_and_work(self):
        self.edit("seed", lambda s: int(s) ^ 1)
        self.edit("gfx_rounds", lambda r: int(r) - 1, "restart2/C")
        self.rejected("schedule/seed mismatch")
        self.rejected("restart2/C row 3")

    def test_missing_cell(self):
        (self.out / "restart3/D.csv").unlink()
        self.rejected("restart3/D: missing")

    def test_split_labels(self):
        self.replace("restart0/B", "ptx_owner=1", "ptx_owner=0")
        self.rejected("restart0/B: 'split: cell=' lines")

    def test_control_without_second_device(self):
        self.replace("restart0/D", "split: distinct_devices=1 identical_config=1\n", "")
        self.rejected("restart0/D: 'split: distinct_devices='")

    def test_idle_gl_gate(self):
        self.replace("restart0/C", "gl_uuid_match=1", "gl_uuid_match=0")
        self.rejected("egl_uuid_match")

    def test_configuration_differs_between_processes(self):
        self.replace("restart2/B", "ptx_family=2", "ptx_family=1")
        self.rejected("'host: chosen ' line differs")

    def test_self_consistent_wrong_revision(self):
        path = self.out / "provenance.json"
        path.write_text(path.read_text().replace(REVISION, "3" * 40))
        self.rejected("base revision " + "3" * 40)

    def test_queue_layout_differs_between_processes(self):
        self.replace("restart3/A", R.BACKEND,
                     "host: queue_family index=0 flags=0xf count=16\n" + R.BACKEND)
        self.rejected("'host: queue_family ' line differs")

    def test_evidence_chain(self):
        """Staged sources, revision, build record, on-node digests and E07's PTX must agree."""
        source, job = self.out.parent / f"{self.out.name}-src", self.out.parent / f"{self.out.name}-job"
        for directory in (source, job):
            self.addCleanup(shutil.rmtree, directory, True)
        built = ("host", "base.ptx", "base.vert.spv", "base.frag.spv")
        staged = (E.E07_PTX, "domain/base.vert.spv", "domain/base.frag.spv", "split/run.py")
        for rel in (*(f"split/{n}" for n in built), *staged):
            (source / rel).parent.mkdir(parents=True, exist_ok=True)
            (source / rel).write_text(Path(rel).name)
        job.mkdir()
        digest = {n: E.sha(source / "split" / n) for n in (*built, "run.py")}
        record = hashlib.sha256(f"{REVISION}\n".encode()).hexdigest()
        (job / "build.sha256").write_text("".join(f"{digest[n]}  {n}\n" for n in built))
        (job / "manifest.sha256").write_text(
            "".join(f"{E.sha(source / r)}  {r}\n" for r in staged[1:]) + f"{record}  base-revision\n")
        for name in ("run.stdout", "run.stderr"):
            (job / name).write_text(name)
        provenance = json.loads((self.out / "provenance.json").read_text())
        provenance["sha256"] = {
            **digest, "../base-revision": record,
            **{f"../domain/base.{s}.spv": digest[f"base.{s}.spv"] for s in ("vert", "frag")}}
        (self.out / "provenance.json").write_text(json.dumps(provenance))
        log = [f"{E.sha(p)}  out/{p.relative_to(self.out).as_posix()}"
               for p in self.out.rglob("*") if p.is_file()]
        log += [f"{E.sha(job / n)}  {n}" for n in ("run.stdout", "run.stderr")]
        (job / "job.log").write_text("\n".join(log + ["run.py exit: 0"]) + "\n")

        def problems():
            return R.analyze(self.out, job, source)["problems"]

        self.assertEqual(problems(), [])
        (source / "split/run.py").write_text("edited")
        self.assertEqual(problems(), ["manifest mismatch: split/run.py"])
        (source / "split/run.py").write_text("run.py")
        (source / E.E07_PTX).write_text("other")
        self.assertEqual(problems(), ["base.ptx differs from E07's"])
        (source / E.E07_PTX).write_text("base.ptx")
        status = self.out / "status.json"
        status.write_text(status.read_text() + " ")
        self.assertEqual(problems(), ["job.log digest mismatch: out/status.json"])


def restarts(times, **solo):
    rows = [{"block": b, "arm": a, "elapsed": t, "skew": 1 if a in E.DUALS else 0}
            for b in range(8) for a, t in {**times, **solo}.items()]
    return [E.timing(rows, [], "x") for _ in range(4)]


class Decision(unittest.TestCase):
    def verdict(self, **changes):
        cells = {c: restarts(COMPRESSED) for c in R.CELLS}
        return R.decide({**cells, **changes})[2]

    def test_threshold_is_inclusive(self):
        self.assertEqual(E.cell_label(restarts(dict(SERIAL, dual_gp=160, dual_pg=160))), E.CANDIDATE)
        self.assertEqual(E.cell_label(restarts(dict(SERIAL, dual_gp=161, dual_pg=161))), E.NOT_MET)

    def test_outcomes_and_d_control(self):
        serial, mixed = restarts(SERIAL), restarts(SERIAL)[:2] + restarts(COMPRESSED)[:2]
        self.assertEqual(self.verdict(), R.RETAINED)
        self.assertEqual(self.verdict(D=serial), R.RETAINED)
        self.assertEqual(self.verdict(B=serial), R.LOSS)
        self.assertEqual(self.verdict(B=serial, D=serial), R.NOT_ISOLATED)
        self.assertEqual(self.verdict(B=mixed), R.UNRESOLVED)
        self.assertEqual(self.verdict(B=serial, D=mixed), R.UNRESOLVED)
        self.assertEqual(self.verdict(B=serial, C=serial), R.LOSS)
        self.assertEqual(self.verdict(A=serial), R.INCONCLUSIVE)

    def test_validity_and_comparability(self):
        for cell in "BCD":
            drift = restarts(COMPRESSED, gfx=112, ptx=112)
            self.assertEqual(self.verdict(**{cell: drift}), R.INCONCLUSIVE)
        # B and D each within 1.10 of A, but not of each other
        self.assertEqual(self.verdict(B=restarts(COMPRESSED, gfx=109, ptx=109),
                                      D=restarts(COMPRESSED, gfx=92, ptx=92)), R.INCONCLUSIVE)
        self.assertEqual(E.cell_label(restarts(SERIAL, ptx=151)), R.INCONCLUSIVE)
        skewed = [{**t, "skew_ok": False} for t in restarts(SERIAL)]
        self.assertEqual(self.verdict(C=skewed), R.INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main()
