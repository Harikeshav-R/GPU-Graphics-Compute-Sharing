#!/usr/bin/env python3
"""E13a: combine the two read-only gate-1 inventories into OUT/result.json.

    python3 -B run.py OUT      (protocol: ../ZINK.md)

OUT must not exist. Nothing is printed. The exit code says only whether the result was
written; the gate decision is its "decision" field. An inventory that raises, is malformed
or contains an identifier is replaced by an inconclusive stub, so it can never pass.
"""
import getpass
import importlib
import json
import os
import re
import socket
import subprocess
import sys

MODULE_TIMEOUT_S = 15
STATUSES = {"device": ("pass", "missing", "denied", "inconclusive"),
            "libraries": ("pass", "missing", "inconclusive")}
LEAKS = (r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
         r"\b[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b",
         r"/users/|/home/|/Users/|/fs/|\.osc\.edu")
# Values of this job that must not appear as whole words.
PRIVATE_ENV = ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_USER", "SLURM_JOB_NODELIST",
               "SLURM_SUBMIT_HOST", "SLURM_SUBMIT_DIR")


def leaks(value):
    text = json.dumps(value)
    if any(re.search(pattern, text) for pattern in LEAKS):
        return True
    host = socket.gethostname()
    private = [host, host.split(".")[0], getpass.getuser()]
    private += [os.environ.get(name, "") for name in PRIVATE_ENV]
    return any(len(word) >= 4 and re.search(r"(?<!\w)%s(?!\w)" % re.escape(word), text)
               for word in private)


def stub(reason, **extra):
    return dict({"status": "inconclusive", "reason": reason, "identity_verified": False,
                 "evidence": {}}, **extra)


def inventory(kind, discover):
    try:
        result = discover()
    except Exception as err:  # the message may hold paths: keep the type only
        return stub("discover-raised", error_type=type(err).__name__)
    try:
        valid = (result["status"] in STATUSES[kind] and isinstance(result["reason"], str)
                 and isinstance(result["evidence"], dict) and bool(result["evidence"])
                 and (kind != "device" or isinstance(result["identity_verified"], bool)))
        if not valid:
            return stub("invalid-result")
        return stub("identifier-withheld") if leaks(result) else result
    except (KeyError, TypeError, ValueError):
        return stub("invalid-result")


def modules():
    """Names of graphics-related environment modules. Lists only; loads nothing."""
    empty = {"status": "unavailable", "mesa_or_zink": [], "related": []}
    # The environment is inherited: `job.sh submit` admits only the site's BASH_ENV, which
    # may be what defines `module`.
    # timeout(1) kills the whole listing group; killing only bash would leave Lmod holding
    # the pipe open.
    argv = ["timeout", "-k", "2", str(MODULE_TIMEOUT_S), "bash", "--noprofile", "--norc", "-c",
            "module -t spider 2>&1"]
    try:
        done = subprocess.run(argv, stdout=subprocess.PIPE, universal_newlines=True,
                              timeout=MODULE_TIMEOUT_S + 5)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return empty
    names = [re.sub(r"\(.*\)$", "", line.strip()) for line in done.stdout.splitlines()]
    names = [n for n in names if re.fullmatch(r"[\w+.-]+(/[\w+.-]*)*", n)]
    if done.returncode or not names:
        return empty
    mesa = sorted({n for n in names if re.search(r"(?i)mesa|zink", n.split("/")[0])})
    related = sorted({n for n in names if re.search(r"(?i)virtualgl|glvnd", n.split("/")[0])})
    found = {"status": "listed", "mesa_or_zink": mesa, "related": related}
    return empty if leaks(found) else found


def decide(device, libraries, listing):
    """(decision, reason). Absence needs a verified GPU; "denied" stays distinct."""
    if not device["identity_verified"]:
        return "inconclusive", "gpu-identity-unverified"
    system = libraries["status"]
    if system == "missing" and (listing["status"] != "listed" or listing["mesa_or_zink"]):
        system = "inconclusive"  # a module may provide what the default environment lacks
    states = (device["status"], system)
    if states == ("pass", "pass"):
        return "pass", "both-inventories-passed"
    for state in ("denied", "missing"):
        if state in states:
            return state, "device=%s,libraries=%s" % states
    return "inconclusive", "device=%s,libraries=%s" % states


def combine(discover_device, discover_libraries, list_modules):
    device = inventory("device", discover_device)
    libraries = inventory("libraries", discover_libraries)
    listing = list_modules()
    decision, reason = decide(device, libraries, listing)
    return {"study": "e13a", "schema": 1, "decision": decision, "reason": reason,
            "e13b_enabled": decision == "pass", "device": device, "libraries": libraries,
            "modules": listing}


def write(out, result):
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    os.mkdir(out, 0o700)
    with open(os.path.join(out, "result.json"), "x") as f:
        f.write(text)


def main(argv):
    if len(argv) != 2:
        sys.exit("usage: run.py OUT")
    if os.path.lexists(argv[1]):
        sys.exit("OUT exists")  # before any discovery
    write(argv[1], combine(lambda: importlib.import_module("device").discover(),
                           lambda: importlib.import_module("libraries").discover(), modules))


if __name__ == "__main__":
    main(sys.argv)
