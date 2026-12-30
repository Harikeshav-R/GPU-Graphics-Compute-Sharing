#!/usr/bin/env python3
"""E03 driver. Usage (from research/queue/): python3 run.py OUTDIR

Runs one pilot process (controls, calibration, lock) and five fresh study
processes of ./host. Every row is written as received, so partial runs are kept.
Host stderr is saved next to each CSV. CUDA_VISIBLE_DEVICES must be exactly the
assigned GPU's full UUID. Records hold no UUID, host name, path or environment.
"""
import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

import analyze as A

HOST = "./host"
ROW_TIMEOUT_S = 120  # backstop only; the host bounds every fence wait at 2 s
SMI = ["nvidia-smi", "--query-gpu=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,"
       "power.draw,temperature.gpu,mig.mode.current", "--format=csv"]
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
HASHED = ("host", "*.spv", "*.ptx", "*.cu", "*.vert", "*.frag", "*.cpp", "*.hpp", "*.py", "*.sh")


class Failure(Exception):
    pass


def command(argv):
    """Read-only provenance command. Raw error text is never recorded."""
    try:
        done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              universal_newlines=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as err:
        return {"error": type(err).__name__}
    if done.returncode != 0:
        return {"exit": done.returncode}
    return {"exit": 0, "output": done.stdout.strip()}


def hashes():
    paths = sorted({p for pattern in HASHED for p in Path(".").glob(pattern) if p.is_file()})
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def clocks():
    """nvidia-smi snapshot of the assigned GPU only; gate: not in MIG mode."""
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not GPU_UUID.fullmatch(assigned):
        raise Failure("CUDA_VISIBLE_DEVICES must be exactly one full GPU UUID")
    snap = command(SMI + ["-i", assigned])
    lines = snap.get("output", "").splitlines()
    mig = lines[1].rsplit(",", 1)[-1].strip() if len(lines) == 2 else None
    if mig not in ("Disabled", "[N/A]"):
        raise Failure("nvidia-smi did not report the assigned GPU as one non-MIG device")
    return snap


def write_json(path, data):
    path.write_text(json.dumps(data, indent=1) + "\n")


class Host:
    """One ./host process answering one CSV row per stdin line, logged to csv_path."""

    def __init__(self, gfx_rounds, ptx_rounds, csv_path):
        self.argv = [HOST, str(gfx_rounds), str(ptx_rounds)]
        self.csv = open(csv_path, "x")
        with open(csv_path.with_suffix(".stderr"), "x") as errors:  # the child keeps its own handle
            try:
                self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=errors, universal_newlines=True)
            except OSError:
                self.csv.close()
                raise
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.rows = 0

    def _pump(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _line(self):
        try:
            line = self.lines.get(timeout=ROW_TIMEOUT_S)
        except queue.Empty:
            raise Failure("host produced no output for %d s" % ROW_TIMEOUT_S)
        if line is None:
            raise Failure("host closed stdout")
        self.csv.write(line)
        self.csv.flush()
        return line.rstrip("\n")

    def header(self):
        if self._line() != A.HEADER:
            raise Failure("unexpected CSV header")

    def trial(self, request, override=False):
        block, arm, seed, gfx_rounds, ptx_rounds = request
        send = "%d %s %d" % (block, arm, seed)
        if override:
            send += " %d %d" % (gfx_rounds, ptx_rounds)
        try:
            self.proc.stdin.write(send + "\n")
            self.proc.stdin.flush()
        except OSError:
            raise Failure("host stopped accepting input")
        row = A.parse_row(self._line())
        self.rows += 1
        A.check_row(row, *request)
        return row

    def close(self, failed):
        """Return the exit status; kill a host that does not finish."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            status = self.proc.wait(timeout=10 if failed else ROW_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            status = self.proc.wait()
        self.csv.close()
        return status


def pilot(host):
    host.header()
    gen = A.pilot_protocol()
    request = next(gen)
    controls = 2 * 2 * len(A.CONTROL_ROUNDS)
    done = 0
    while True:
        row = host.trial(request, override=True)
        if done < controls:
            _, arm, seed, gfx_rounds, ptx_rounds = request
            if row["words"] != A.expected_words([(arm, seed, gfx_rounds, ptx_rounds)])[0]:
                raise Failure("control output differs from the CPU oracle (%s)" % arm)
        done += 1
        try:
            request = gen.send(row["elapsed_ns"])
        except StopIteration as stop:
            return stop.value


def restart(host, index, locked):
    host.header()
    for block, arm, seed in A.restart_schedule(index):
        host.trial((block, arm, seed) + locked)


def run_process(out, status, name, rounds, body):
    record = {"name": name, "clocks_before": clocks()}
    status["processes"].append(record)
    host = Host(*rounds, out / (name + ".csv"))
    record["argv"] = host.argv
    failed = True
    try:
        result = body(host)
        failed = False
    finally:
        record["exit"] = host.close(failed)
        record["rows"] = host.rows
        write_json(out / "status.json", status)
    if record["exit"] != 0:
        raise Failure("host exit status %d" % record["exit"])
    record["clocks_after"] = clocks()
    return result


def execute(out, status):
    provenance = {
        "sha256": hashes(),
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": command(["git", "rev-parse", "HEAD"]),
        "local_changes": command(["git", "status", "--porcelain", "--", "."]),
        "gxx": command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "restarts": A.RESTARTS, "blocks": A.BLOCKS,
                     "warmup_blocks": A.WARMUP_BLOCKS, "validation_layers": False},
    }
    write_json(out / "provenance.json", provenance)

    locked = run_process(out, status, "pilot", (A.CAL_START, A.CAL_START), pilot)
    write_json(out / "lock.json",
               {"gfx_rounds": locked[0], "ptx_rounds": locked[1], "sha256": provenance["sha256"]})
    for index in range(A.RESTARTS):
        if hashes() != provenance["sha256"]:
            raise Failure("binaries or sources changed after the lock")
        run_process(out, status, "restart%d" % index, locked,
                    lambda host: restart(host, index, locked))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 run.py OUTDIR")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit("run: %s is not empty; refusing to overwrite collected data" % out)
    status = {"complete": False, "error": None, "processes": []}
    try:
        execute(out, status)
        status["complete"] = True
    except (Failure, A.CalibrationError, ValueError) as err:
        status["error"] = str(err)
    except Exception as err:  # OS and tool errors can quote private paths
        status["error"] = type(err).__name__
    except BaseException as err:
        status["error"] = type(err).__name__
        raise
    finally:
        write_json(out / "status.json", status)
    if status["error"] is not None:
        sys.exit("run: stopped: %s" % status["error"])


if __name__ == "__main__":
    main()
