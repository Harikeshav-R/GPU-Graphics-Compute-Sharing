#!/usr/bin/env python3
"""Independent replay of e18/cases.jsonl: python3 verify.py path/to/e18/cases.jsonl

Recomputes each case's queue layout from the recorded fake families and compares
it with the recorded vkCreateDevice arguments. The fake's other inputs (request,
extension, feature, BDA, gate faults) are not recorded: the case name stands for
them. Queue retrieval is not observed here (fake creation always fails).
"""

import json
import sys

GRAPHICS, COMPUTE, SPARSE = 0x1, 0x2, 0x8
VIDEO_OR_OPTICAL = 0x20 | 0x40 | 0x100
CUDA_EXT = "VK_NV_cuda_kernel_launch"
CUDA_STYPE = 1000307003
A100 = [[0xF, 16], [0xC, 2], [0xE, 8], [0x2C, 5], [0x10C, 1]]

OFF = "off-default off-a100 off-nothing-offered".split()
ACCEPT = """basic a100 compute-family-first first-of-two-compute video-families-ignored
sparse-after-compute sparse-collision-merged sparse-collision-skipped
empty-compute-skipped""".split()
# Rejected because of the offered families alone.
REJECT_TOPOLOGY = """sparse-collision-single no-compute-only-family two-graphics-families
compute-family-empty no-graphics-family""".split()
# Rejected for another fault; the families alone must be acceptable.
REJECT_FAULT = """extension-absent extension-revision-1 extension-revision-3
extension-count-fails extension-fill-fails extension-count-changes feature-false bda-missing
refusal-is-final request-empty request-0 request-2 request-11 request-true
gate-libgl-software gate-instance-fails gate-cpu-device gate-uuid-unset gate-wrong-uuid
gate-no-drm-extension gate-plural-late gate-swapped-late""".split()
CASES = OFF + ACCEPT + REJECT_TOPOLOGY + REJECT_FAULT


def graphics(families):
    return [i for i, (flags, _) in enumerate(families) if flags & GRAPHICS]


def compute_only(families):
    return [i for i, (flags, _) in enumerate(families) if flags & (GRAPHICS | COMPUTE) == COMPUTE]


def zink_families(families):
    """(graphics, sparse) as unchanged Zink picks them, or None without graphics."""
    gfx = graphics(families)
    if not gfx:
        return None
    sparse = [i for i, (f, _) in enumerate(families) if f & SPARSE and not f & GRAPHICS]
    return gfx[0], sparse[-1] if sparse else gfx[0]


def ptx_family(families):
    """First compute-only family with a free queue, or None."""
    zink = zink_families(families)
    if zink is None:
        return None
    return next((i for i in compute_only(families) if families[i][1] > (i == zink[1])), None)


def layout(families, ptx):
    """Expected [(family, queue_count)] in order; ptx None means Zink alone."""
    gfx, sparse = zink_families(families)
    queues = [[gfx, 1]] + ([[sparse, 1]] if sparse != gfx else [])
    if ptx is not None:
        for queue in queues:
            if queue[0] == ptx:
                queue[1] += 1
                break
        else:
            queues.append([ptx, 1])
    return [tuple(q) for q in queues]


def shape_holds(name, families):
    """Whether the recorded families really exercise what the case name claims."""
    gfx, compute, ptx = graphics(families), compute_only(families), ptx_family(families)
    zink = zink_families(families)
    sparse = zink[1] if zink and zink[1] != zink[0] else None
    if name in ("a100", "off-a100"):
        return families == A100
    if name == "compute-family-first":
        return ptx is not None and ptx < gfx[0]
    if name == "first-of-two-compute":
        return len([i for i in compute if families[i][1]]) >= 2 and ptx == compute[0]
    if name == "video-families-ignored":
        return ptx is not None and any(
            f & VIDEO_OR_OPTICAL and not f & COMPUTE for f, _ in families[:ptx])
    if name == "sparse-after-compute":
        return ptx is not None and sparse is not None and sparse > ptx
    if name == "sparse-collision-merged":
        return sparse is not None and ptx == sparse
    if name in ("sparse-collision-skipped", "sparse-collision-single"):
        collides = sparse is not None and compute[:1] == [sparse] and families[sparse][1] == 1
        return collides and (ptx is None) == (name == "sparse-collision-single")
    if name == "empty-compute-skipped":
        return ptx is not None and any(families[i][1] == 0 for i in compute if i < ptx)
    if name == "compute-family-empty":
        return bool(gfx and compute) and all(families[i][1] == 0 for i in compute)
    if name == "no-compute-only-family":
        return bool(gfx) and not compute
    if name == "two-graphics-families":
        return len(gfx) >= 2
    if name == "no-graphics-family":
        return not gfx
    return True


def check_create(record, families, ptx, baseline, need):
    create = record["create"]
    need(record["create_device"] == 1 and isinstance(create, dict), "expected one vkCreateDevice")
    if not isinstance(create, dict):
        return
    need(create["device_match"] is True, "wrong physical device")

    queues = create["queues"]
    expected = layout(families, ptx)
    got = [(q["family"], q["queue_count"]) for q in queues]
    need(got == expected, f"queue layout {got}, expected {expected}")
    need(create["queue_infos"] == record["queue_infos"] == len(queues), "queue_infos count")
    need(len({q["family"] for q in queues}) == len(queues), "duplicate queue family")
    for q in queues:
        family, count = q["family"], q["queue_count"]
        need(0 <= family < len(families) and 0 < count <= families[family][1],
             f"family {family} count {count} out of range")
        need(q["flags"] == 0, "nonzero queue create flags")
        need(q["priorities_read"] == count == len(q["priorities"])
             and all(p == 0.0 for p in q["priorities"]),
             f"family {family} priorities {q['priorities']}")

    names = create["extensions"]
    want_cuda = int(ptx is not None)
    need(create["ext_count"] == len(names), "extension list truncated")
    need(len(set(names)) == len(names), "duplicate extension")
    need(create["cuda_ext_occurrences"] == names.count(CUDA_EXT) == want_cuda,
         "CUDA extension occurrences")

    stypes = create["chain_stypes"]
    need(create["chain_complete"] is True, "pNext chain truncated")
    need(len(set(stypes)) == len(stypes), "duplicate sType")
    need(record["cuda_structs"] == create["cuda_structs"] == stypes.count(CUDA_STYPE) == want_cuda,
         "CUDA feature struct count")
    if want_cuda:
        position = create["cuda_position"]
        need(position == 0 and stypes[:1] == [CUDA_STYPE], "CUDA feature struct not prepended")
        need(create["cuda_value"] == 1, "CUDA feature not enabled")
    else:
        need(create["cuda_position"] is None and create["cuda_value"] is None,
             "CUDA feature present")
    need(create["vulkan12_structs"] == 1 and create["bda_value"] == 1,
         "bufferDeviceAddress not enabled")

    # Everything Zink passed by itself must be what it passes with E18 off.
    if baseline is None:
        need(False, "no off-default baseline to compare with")
        return
    need(names == baseline["extensions"] + [CUDA_EXT] * want_cuda, "Zink extensions changed")
    need(stypes == [CUDA_STYPE] * want_cuda + baseline["chain_stypes"], "Zink pNext chain changed")
    need(create["enabled_features_null"] is baseline["enabled_features_null"],
         "pEnabledFeatures presence changed")


def verify(lines):
    errors, records, summaries = [], {}, []
    for line in lines:
        row = json.loads(line)
        if "cases" in row:
            summaries.append(row)
        elif "exit" in row:
            errors.append(f"{row['case']}: exit {row['exit']}")
        elif "pass" in row:
            if row["case"] in records:
                errors.append(f"{row['case']}: duplicate record")
            records[row["case"]] = row

    if missing := [n for n in CASES if n not in records]:
        errors.append(f"missing cases: {' '.join(missing)}")
    if unknown := [n for n in records if n not in CASES]:
        errors.append(f"unknown cases: {' '.join(unknown)}")
    if summaries != [{"cases": len(CASES), "failed": 0}] or json.loads(lines[-1]) != summaries[-1]:
        errors.append(f"bad summary: {summaries}")

    baseline = (records.get("off-default") or {}).get("create")
    for name in CASES:
        record = records.get(name)
        if record is None:
            continue

        def need(ok, what):
            if not ok:
                errors.append(f"{name}: {what}")

        families = record["fake_input_offered_families"]
        need(record["pass"] is True, "harness reported failure")
        need(record["bad_args"] == 0, "unexpected fake calls")
        need(shape_holds(name, families), f"families do not match the case name: {families}")
        ptx = ptx_family(families)

        if name in OFF:
            need(record["ext_queries"] == record["feature_queries"] == 0, "E18 queried while off")
            if zink_families(families):
                check_create(record, families, None, baseline, need)
            else:
                need(False, "no graphics family")
        elif name in ACCEPT:
            need(record["ext_queries"] == 2 and record["feature_queries"] == 1,
                 "expected extension count+fill and one feature query")
            if ptx is None:
                need(False, "families offer no usable PTX queue")
            else:
                check_create(record, families, ptx, baseline, need)
        else:
            need((ptx is None) == (name in REJECT_TOPOLOGY),
                 "families must alone explain a topology refusal, and only that")
            need(record["create_device"] == 0 and record["create"] is None
                 and record["queue_infos"] == 0 and record["cuda_structs"] == 0,
                 "vkCreateDevice reached on a refusal")
    return errors


def main(argv):
    if len(argv) != 2:
        print("usage: verify.py e18/cases.jsonl", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as file:
        lines = file.read().splitlines()
    errors = verify(lines) if lines else ["empty file"]
    for error in errors:
        print(f"verify.py: {error}", file=sys.stderr)
    if not errors:
        print(f"verify.py: {len(CASES)} cases replayed: {len(OFF)} off, {len(ACCEPT)} accepted, "
              f"{len(REJECT_TOPOLOGY) + len(REJECT_FAULT)} refused")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
