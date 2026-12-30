#!/usr/bin/env python3
"""Replay sensitivity: python3 mutate.py path/to/accepted/cases.jsonl

Applies one change at a time to an in-memory copy of accepted records and
requires verify.py to reject each. It tests the replay, not the production code
or the harness. Exit 0 all rejected, 1 otherwise.
"""

import json
import sys

from verify import COMMANDS, verify


def find(rows, case, op, name=None):
    events = rows[case]["events"]
    return events, next(
        i for i, e in enumerate(events)
        if e["op"] == op and (name is None or e["name"] == name))


def renumber(events):
    for i, event in enumerate(events):
        event["seq"] = i


def edit(case, op, key, value, name=None):
    def apply(rows):
        events, i = find(rows, case, op, name)
        events[i][key] = value
    return apply


def drop(case, op, name=None):
    def apply(rows):
        events, i = find(rows, case, op, name)
        del events[i]
        renumber(events)
    return apply


def copy(case, op, source, name=None):
    """Insert a copy of an event of `source` before the case's destroy_device."""
    def apply(rows):
        other, i = find(rows, source, op, name)
        events, at = find(rows, case, "destroy_device")
        events.insert(at, dict(other[i]))
        renumber(events)
    return apply


def move(case, op, target):
    def apply(rows):
        events, i = find(rows, case, op)
        event = events.pop(i)
        _, j = find(rows, case, target)
        events.insert(j + 1, event)
        renumber(events)
    return apply


def reverse_alias(rows):
    pair = rows["alias-queue-gfx"]["inputs"]["alias_queues"][0]
    pair.reverse()


def set_input(case, key, value):
    def apply(rows):
        rows[case]["inputs"][key] = value
    return apply


def create_result(case, result):
    """Input and observed result changed together."""
    def apply(rows):
        rows[case]["inputs"]["create"] = result
        events, i = find(rows, case, "create_device")
        events[i]["result"] = result
    return apply


def swap_pointers(rows):
    events, i = find(rows, "on-basic", "gdpa", FIRST)
    _, j = find(rows, "on-basic", "gdpa", LAST)
    events[i]["fp"], events[j]["fp"] = events[j]["fp"], events[i]["fp"]


def remove_record(rows):
    del rows["on-basic"]


FIRST, LAST = COMMANDS[0], COMMANDS[-1]
MUTATIONS = {
    "lookup on wrong device": edit("on-basic", "gdpa", "dev", "X1", FIRST),
    "queue from wrong device": edit("on-basic", "get_queue", "dev", "X1"),
    "destroy of wrong device": edit("on-basic", "destroy_device", "dev", "X1"),
    "foreign function pointer": edit("on-basic", "gdpa", "fp", "device:X1", FIRST),
    "swapped function pointer": edit("on-basic", "gdpa", "fp", f"device:{LAST}", FIRST),
    "destroy removed": drop("on-basic", "destroy_device"),
    "destroy doubled": copy("on-basic", "destroy_device", "on-basic"),
    "destroy before lookups": move("on-basic", "destroy_device", "get_queue"),
    "destroy after instance": move("on-basic", "destroy_device", "destroy_instance"),
    "required lookup removed": drop("on-basic", "gdpa", LAST),
    "module cache looked up": edit("on-basic", "gdpa", "name", "vkGetCudaModuleCacheNV", LAST),
    "lookup after NULL": copy("missing-create-module", "gdpa", "on-basic", LAST),
    "NULL then stop marker": copy("missing-launch", "time_domains", "on-basic"),
    "CUDA lookup while off": copy("off-basic", "gdpa", "on-basic", FIRST),
    "CUDA lookup after failed create": lambda rows: rows["create-error"]["events"].append(
        dict(rows["on-basic"]["events"][find(rows, "on-basic", "gdpa", FIRST)[1]],
             seq=len(rows["create-error"]["events"]))),
    "queue index changed": edit("on-sparse-collision", "get_queue", "index", 7),
    "queue retrieval removed": drop("on-basic", "get_queue"),
    "fallback used on success": edit("on-basic", "destroy_device", "via", "instance"),
    "lookup by another route": lambda rows: rows["on-basic"]["events"].append(
        {"op": "gdpa_wrong_route", "route": "instance", "name": FIRST,
         "seq": len(rows["on-basic"]["events"])}),
    "alias direction reversed": reverse_alias,
    "sparse alias not injected": set_input("alias-sparse-gfx", "alias_queues", []),
    "CUDA lookup after sparse alias": copy("alias-sparse-gfx", "gdpa", "on-basic", FIRST),
    "create error changed": create_result("create-error", -1),
    "stale create error changed": create_result("create-error-stale", -3),
    "basic layout changed": set_input("on-basic", "families", [[7, 2], [6, 1]]),
    "off layout changed": set_input("off-basic", "families", [[7, 1]]),
    "fault layout changed": set_input("missing-launch", "families", [[7, 1], [6, 2]]),
    "collision layout changed": set_input(
        "on-sparse-collision", "families", [[3, 16], [12, 2], [14, 4]]),
    "pointers exchanged": swap_pointers,
    "device pointer as fallback": edit(
        "on-basic", "gipa", "fp", "device:vkDestroyDevice"),
    "queue handle changed": edit("on-basic", "get_queue", "queue", "Q9.9"),
    "record removed": remove_record,
}


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
    if errors := verify(lines):
        print("unmutated records rejected:", *errors, sep="\n")
        return 1

    def rejected(mutated):
        return bool(verify(mutated))

    survivors = []
    for label, apply in MUTATIONS.items():
        rows = [json.loads(line) for line in lines]
        by_case = {r["case"]: r for r in rows if "events" in r}
        apply(by_case)
        kept = [r for r in rows if "events" not in r or r["case"] in by_case]
        if not rejected([json.dumps(r) for r in kept]):
            survivors.append(label)
    if not rejected(lines[-1:] + lines):
        survivors.append("duplicate summary")
    record = next(line for line in lines if '"events"' in line)
    if not rejected([record] + lines):
        survivors.append("duplicate case")

    total = len(MUTATIONS) + 2
    print(f"rejected {total - len(survivors)}/{total}")
    for label in survivors:
        print(f"accepted: {label}")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
