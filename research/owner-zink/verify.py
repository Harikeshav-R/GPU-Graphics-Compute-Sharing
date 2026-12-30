#!/usr/bin/env python3
"""Independent replay of e19/cases.jsonl: python3 verify.py path/to/cases.jsonl

Each case's explicit inputs are checked against its name, then the whole event
stream the fake observed is compared with one derived from the E19 contract.
Harness pass flags are not used. Everything replayed is synthetic: it shows call
arguments and order against a fake, nothing about a driver.

Exit 0 accepted, 1 rejected, 2 usage.
"""

import json
import sys

GRAPHICS, COMPUTE, SPARSE = 0x1, 0x2, 0x8
BASIC = [[0x7, 1], [0x6, 1]]
A100 = [[0xF, 16], [0xC, 2], [0xE, 8], [0x2C, 5], [0x10C, 1]]
COLLISION = [[0x3, 16], [0xC, 2], [0xE, 8]]
# Every other case offers BASIC.
FAMILIES = {
    "off-a100": A100,
    "on-a100": A100,
    "null-queue-sparse": A100,
    "alias-queue-sparse": A100,
    "alias-sparse-gfx": A100,
    "on-sparse-collision": COLLISION,
}
# VK_ERROR_INITIALIZATION_FAILED and VK_ERROR_OUT_OF_DEVICE_MEMORY.
CREATE_RESULT = {"create-error": -3, "create-error-stale": -2}
CUDA_EXT = "VK_NV_cuda_kernel_launch"
# Resolution order.
COMMANDS = [
    "vkCreateCudaModuleNV",
    "vkCreateCudaFunctionNV",
    "vkCmdCudaLaunchKernelNV",
    "vkDestroyCudaModuleNV",
    "vkDestroyCudaFunctionNV",
]
MISSING = dict(zip(
    "create-module create-function launch destroy-module destroy-function".split(),
    COMMANDS))
CASES = (
    "off-basic off-a100 on-basic on-a100 on-sparse-collision on-repeat".split()
    + [f"missing-{n}" for n in MISSING]
    + """null-queue-gfx null-queue-sparse null-queue-ptx alias-queue-gfx
    alias-queue-sparse alias-sparse-gfx null-get-queue no-destroy-core
    no-destroy-table create-error create-error-stale create-null-success refuse-feature
    veto-uuid""".split()
)
def zink_families(families):
    """(graphics, sparse) as unchanged Zink picks them."""
    gfx = next(i for i, (flags, _) in enumerate(families) if flags & GRAPHICS)
    sparse = [i for i, (f, _) in enumerate(families) if f & SPARSE and not f & GRAPHICS]
    return gfx, sparse[-1] if sparse else gfx


def roles(families, on):
    """{role: (family, index)} for the queues Zink must retrieve, in order."""
    gfx, sparse = zink_families(families)
    out = {"gfx": (gfx, 0)}
    if sparse != gfx:
        out["sparse"] = (sparse, 0)
    if on:
        family = next(
            i for i, (f, n) in enumerate(families)
            if f & (GRAPHICS | COMPUTE) == COMPUTE and n > (i == sparse))
        out["ptx"] = (family, int(family == sparse))
    return out


def layout(queues):
    counts = {}
    for family, _ in queues.values():
        counts[family] = counts.get(family, 0) + 1
    return [{"family": f, "count": n} for f, n in counts.items()]


def expected_inputs(name, queues):
    want = {
        "families": FAMILIES.get(name, BASIC),
        "create": CREATE_RESULT.get(name, 0),
        "request": None if name.startswith("off-") else "1",
        "missing_device": [],
        "null_queues": [],
        "alias_queues": [],
        "destroy_trampoline": name != "no-destroy-core",
        "veto": "wrong-uuid" if name == "veto-uuid" else None,
        "feature": name != "refuse-feature",
        "create_null_device": name == "create-null-success",
        "create_stale": name == "create-error-stale",
        "repeat": name == "on-repeat",
    }
    if name.startswith("missing-"):
        want["missing_device"] = [MISSING[name.removeprefix("missing-")]]
    elif name == "null-get-queue":
        want["missing_device"] = ["vkGetDeviceQueue"]
    elif name == "no-destroy-table":
        want["missing_device"] = ["vkDestroyDevice"]
    elif name.startswith("null-queue-"):
        want["null_queues"] = [list(queues[name.removeprefix("null-queue-")])]
    elif name == "alias-sparse-gfx":
        want["alias_queues"] = [[list(queues["gfx"]), list(queues["sparse"])]]
    elif name.startswith("alias-queue-"):
        target = queues[name.removeprefix("alias-queue-")]
        want["alias_queues"] = [[list(target), list(queues["ptx"])]]
    return want


def token(queues, inputs, slot):
    if list(slot) in inputs["null_queues"]:
        return None
    for first, second in inputs["alias_queues"]:
        if second == list(slot):
            slot = first
    return f"Q{slot[0]}.{slot[1]}"


def expected_events(name, inputs, queues):
    """Events without seq; create_device carries only result and device."""
    on = inputs["request"] == "1"
    teardown = [{"op": "destroy_instance"}, {"op": "dl_close"}]
    events = []
    # An E18 refusal comes before the opt-in's trampoline lookup, the E16 veto after.
    if name == "refuse-feature":
        return teardown
    if on:
        fp = "instance:vkDestroyDevice" if inputs["destroy_trampoline"] else None
        events.append({"op": "gipa", "name": "vkDestroyDevice", "fp": fp})
    if name in ("no-destroy-core", "veto-uuid"):
        return events + teardown

    failed = name.startswith("create-error")
    device = None if name in ("create-error", "create-null-success") else "D1"
    events.append({"op": "create_device", "result": inputs["create"], "device": device})
    if failed or name == "create-null-success":
        return events + teardown

    def lookup(command):
        fp = None if command in inputs["missing_device"] else f"device:{command}"
        return {"op": "gdpa", "dev": "D1", "name": command, "fp": fp}

    def destroy(via):
        return [{"op": "destroy_device", "dev": "D1", "via": via}] + teardown

    # The device dispatch table load.
    events += [lookup("vkDestroyDevice"), lookup("vkGetDeviceQueue")]
    if name == "no-destroy-table":
        return events + destroy("instance")
    if name == "null-get-queue":
        return events + destroy("device")

    got = {}
    for role, slot in queues.items():
        got[role] = token(queues, inputs, slot)
        events.append({"op": "get_queue", "dev": "D1", "family": slot[0],
                       "index": slot[1], "queue": got[role]})
    if on:
        # Distinct requests must give distinct, non-null handles.
        if None in got.values() or len(set(got.values())) != len(got):
            return events + destroy("device")
        for command in COMMANDS:
            events.append(lookup(command))
            if command in inputs["missing_device"]:
                return events + destroy("device")
    # The stop marker: Zink's calibrated-timestamp check, sizing then filling.
    events += [{"op": "time_domains", "fill": False}, {"op": "time_domains", "fill": True}]
    return events + destroy("device")


def check_case(name, record):
    """Errors for one record; raises on a malformed one."""
    errors = []

    def need(ok, what):
        if not ok:
            errors.append(f"{name}: {what}")

    inputs, events = record["inputs"], record["events"]
    on = not name.startswith("off-")
    queues = roles(FAMILIES.get(name, BASIC), on)

    want = expected_inputs(name, queues)
    for key, value in want.items():
        got = inputs[key]
        need(got == value and type(got) is type(value), f"input {key}={got!r}, expected {value!r}")
    need(set(inputs) == set(want), f"input keys {sorted(inputs)}")

    # A second initialisation opens the render node again but stops before the
    # loader. A CUDA lookup by another route is an event, so it fails below.
    status = record["status"]
    need(status == {"bad_args": 0, "open_render": 1 + want["repeat"],
                    "dl_open": 1, "dl_close": 1}, f"status {status}")

    need([e["seq"] for e in events] == list(range(len(events))), "seq not consecutive")
    got = [{k: v for k, v in e.items() if k != "seq"} for e in events]
    for event in got:
        if event["op"] == "create_device":
            need(event.pop("queues") == layout(queues), "created queue layout")
            need(event.pop("extensions").count(CUDA_EXT) == on, "CUDA extension occurrences")
            need(event.pop("cuda_feature") is on, "CUDA feature")
    # Table load order is Mesa's, not part of the contract.
    table = [i for i, e in enumerate(got)
             if e["op"] == "gdpa" and e["name"] in ("vkDestroyDevice", "vkGetDeviceQueue")]
    if len(table) == 2 and table[1] == table[0] + 1:
        got[table[0]:table[1] + 1] = sorted(
            got[table[0]:table[1] + 1], key=lambda e: e["name"])

    expected = expected_events(name, want, queues)
    if got != expected:
        at = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
                  min(len(got), len(expected)))
        need(False, f"event {at}: got {got[at:at + 1]}, expected {expected[at:at + 1]}")
    return errors


def verify(lines):
    errors, records, summaries, fd_deltas = [], {}, [], []
    for line in lines:
        row = json.loads(line)
        if "cases" in row:
            summaries.append(row)
        elif "exit" in row:
            errors.append(f"{row['case']}: exit {row['exit']}")
        elif "fd_delta" in row:
            fd_deltas.append(row["case"])
            if row["fd_delta"] != 0:
                errors.append(f"{row['case']}: fd_delta {row['fd_delta']}")
        elif row["case"] in records:
            errors.append(f"{row['case']}: duplicate record")
        else:
            records[row["case"]] = row

    if missing := [n for n in CASES if n not in records]:
        errors.append(f"missing cases: {' '.join(missing)}")
    if unknown := [n for n in records if n not in CASES]:
        errors.append(f"unknown cases: {' '.join(unknown)}")
    if sorted(fd_deltas) != sorted(CASES):
        errors.append("fd_delta lines do not cover each case exactly once")
    if summaries != [{"cases": len(CASES), "failed": 0}] or json.loads(lines[-1]) != summaries[-1]:
        errors.append(f"bad summary: {summaries}")

    for name in CASES:
        if name in records:
            try:
                errors += check_case(name, records[name])
            except (KeyError, TypeError, ValueError, AttributeError, StopIteration) as e:
                errors.append(f"{name}: malformed record: {e!r}")
    return errors


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as f:
            lines = [line for line in f.read().splitlines() if line.strip()]
        errors = verify(lines)
    except (OSError, KeyError, TypeError, ValueError, IndexError) as e:
        errors = [f"unreadable records: {e!r}"]
    for error in errors:
        print(error)
    if not errors:
        print(f"replayed {len(CASES)} cases")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
