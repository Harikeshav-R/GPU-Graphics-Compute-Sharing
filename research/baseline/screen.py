"""E01 stock-arm screen of one Nsight Systems 2024.7 SQLite export.

Usage: python3 screen.py report.sqlite > summary.csv

Expects one CUDA and one GL worker, 12 batches (2 warm-up) of 8 frames: 96 kernels,
96 (short) or 12288 glDrawArrays, and 8 glReadPixels after each batch's draws.
Tables follow export schema 3.16.3:
https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html

The intersection is between GPU timestamp ranges. It does not show concurrent execution.
"""
import bisect
import contextlib
import csv
import itertools
import pathlib
import sqlite3
import sys
from collections import Counter

BATCHES, WARMUP, FRAMES, STRIPS = 12, 2, 8, 128
MODES = {BATCHES * FRAMES: "short", BATCHES * FRAMES * STRIPS: "long"}
DRAW, READ = "glDrawArrays", "glReadPixels"
# Calls allowed between the endpoint draws of a clean range: state changes and submission.
# Anything else (clear, copy, readback, sync, wait, query, unknown) rejects the range.
BENIGN = {
    DRAW, "glScissor", "glViewport", "glUseProgram", "glBindFramebuffer",
    "glBindVertexArray", "glEnable", "glDisable", "glFlush", "glGetError",
}
BENIGN_PREFIXES = ("glUniform", "glProgramUniform")


def union(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def length(merged):
    return sum(end - start for start, end in merged)


def intersection(a, b):
    total = i = j = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def na_sum(values):
    known = [v for v in values if v != "NA"]
    return sum(known) if known else "NA"


def screen(db, emit):
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def rows(table, sql):
        return db.execute(sql).fetchall() if table in tables else []

    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME",
                  "OPENGL_API", "OPENGL_WORKLOAD", "DIAGNOSTIC_EVENT"):
        emit("table", table, rows(table, f"SELECT count(*) FROM {table}")[0][0]
             if table in tables else "absent")
    for value, in rows("META_DATA_EXPORT",
                       "SELECT value FROM META_DATA_EXPORT WHERE name='EXPORT_SCHEMA_VERSION'"):
        emit("meta", "schema_version", value)

    strings = dict(rows("StringIds", "SELECT id, value FROM StringIds"))

    # OpenGL API stream. Process key = serialized GlobalId without the thread bits.
    api = rows("OPENGL_API", """SELECT globalTid >> 24, start, nameId, correlationId
                                FROM OPENGL_API ORDER BY start""")
    for name, count in sorted(Counter(strings.get(r[2], "NULL") for r in api).items()):
        emit("gl_api", name, count)
    gl_procs = {r[0] for r in api if strings.get(r[2]) == DRAW}
    gl_proc = next(iter(gl_procs)) if len(gl_procs) == 1 else None
    calls = [r for r in api if r[0] == gl_proc]
    names = [strings.get(r[2], "NULL") for r in calls]
    draw_at = [i for i, name in enumerate(names) if name == DRAW]
    read_starts = [calls[i][1] for i, name in enumerate(names) if name == READ]
    mode = MODES.get(len(draw_at))
    per_batch = len(draw_at) // BATCHES if mode else 0
    # A missing API record could hide a readback inside a range, so require the exact pattern.
    runs = [(name, sum(1 for _ in group))
            for name, group in itertools.groupby(n for n in names if n in (DRAW, READ))]
    sequence_ok = (gl_proc is not None and mode is not None
                   and runs == [(DRAW, per_batch), (READ, FRAMES)] * BATCHES)

    kernels = rows("CUPTI_ACTIVITY_KIND_KERNEL", """SELECT globalPid >> 24, start, end, deviceId, shortName
                   FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start""")
    cuda_procs = {k[0] for k in kernels}
    bad_kernels = sum(not (k[2] > k[1]) for k in kernels)
    recurrence_count = sum(strings.get(k[4]) == "recurrence" for k in kernels)
    cuda_ok = (len(kernels) == recurrence_count == BATCHES * FRAMES and not bad_kernels
               and len(cuda_procs) == 1 and None not in cuda_procs and gl_proc not in cuda_procs
               and len({k[3] for k in kernels}) == 1)
    launches = sum("LaunchKernel" in strings.get(n, "") for n, in rows(
        "CUPTI_ACTIVITY_KIND_RUNTIME", "SELECT nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"))

    emit("meta", "mode", mode or "unknown")
    emit("meta", "gl_sequence_ok", int(sequence_ok) if api else "NA")
    emit("meta", "cuda_coverage_ok", int(cuda_ok) if kernels else "NA")
    emit("count", "cuda_launch_api", launches)
    emit("count", "cuda_kernels", len(kernels))
    emit("count", "recurrence_kernels", recurrence_count)
    emit("count", "cuda_kernels_nonpositive", bad_kernels)
    emit("count", "cuda_processes", len(cuda_procs))
    emit("count", "cuda_devices", len({k[3] for k in kernels}))
    emit("count", "gl_draw_processes", len(gl_procs))
    emit("count", "gl_draws", len(draw_at))
    emit("count", "gl_read_pixels", len(read_starts))

    # Map (correlationId, nameId) of a GL-process call to its position; None if ambiguous.
    position = {}
    for i, (_, _, name_id, corr) in enumerate(calls):
        if corr is not None:
            position[corr, name_id] = None if (corr, name_id) in position else i

    pairs, positive_pairs, kinds, rejected_by = Counter(), Counter(), Counter(), Counter()
    spans = [[] for _ in range(BATCHES)]
    covered = [set() for _ in range(BATCHES)]
    in_any_range = set()
    nonpositive = 0
    for start, end, proc, end_proc, corr, end_corr, name_id, end_name_id in rows(
            "OPENGL_WORKLOAD", """SELECT start, end, globalTid >> 24, endGlobalTid >> 24,
            correlationId, endCorrelationId, nameId, endNameId FROM OPENGL_WORKLOAD"""):
        first, last = strings.get(name_id, "NULL"), strings.get(end_name_id, "NULL")
        positive = end is not None and end > start
        pairs[first, last] += 1
        positive_pairs[first, last] += positive
        nonpositive += not positive

        i = j = None
        if proc == gl_proc and end_proc in (None, gl_proc):
            i = position.get((corr, name_id))
            j = position.get((end_corr, end_name_id))
        resolved = i is not None and j is not None and i <= j
        draws = range(bisect.bisect_left(draw_at, i), bisect.bisect_right(draw_at, j)) if resolved else ()
        in_any_range.update(draws)

        if not positive:
            continue
        if first != DRAW or last != DRAW:
            kinds["other_endpoints"] += 1
        elif not (resolved and sequence_ok):
            kinds["inconclusive_draw_endpoints"] += 1
        else:
            inside = {n for n in names[i:j + 1]
                      if n not in BENIGN and not n.startswith(BENIGN_PREFIXES)}
            if inside:
                kinds["rejected_non_draw_inside"] += 1
                rejected_by.update(inside)
            else:
                # Readbacks separate batches and reject a range, so one batch holds all draws.
                batch = draws[0] // per_batch
                kinds["clean"] += 1
                spans[batch].append((start, end))
                covered[batch].update(draws)

    emit("count", "gl_draws_in_any_range",
         len(in_any_range) if "OPENGL_WORKLOAD" in tables and calls else "NA")
    emit("count", "gl_ranges_nonpositive", nonpositive)
    for (first, last), count in sorted(pairs.items()):
        emit("gl_pair", first, last, count, positive_pairs[first, last])
    for kind in ("clean", "rejected_non_draw_inside", "inconclusive_draw_endpoints", "other_endpoints"):
        emit("gl_range", kind, kinds[kind])
    for name, count in sorted(rejected_by.items()):
        emit("gl_reject", name, count)

    if "DIAGNOSTIC_EVENT" in tables:
        for severity, count, loss in db.execute("""SELECT severity, count(*),
                sum(text LIKE '%drop%' OR text LIKE '%lost%' OR text LIKE '%overflow%'
                    OR text LIKE '%incomplete%' OR text LIKE '%missing%')
                FROM DIAGNOSTIC_EVENT GROUP BY severity ORDER BY severity"""):
            emit("diag", severity, count, loss)

    qualified = sequence_ok and "OPENGL_WORKLOAD" in tables
    emit("batch", "index", "phase", "cuda_kernels", "gl_draws", "clean_ranges", "clean_draws",
         "cuda_union_ns", "clean_gl_union_ns", "overlap_ns", "cuda_within_gl_batch")
    results = []
    for b in range(BATCHES):
        phase = "warmup" if b < WARMUP else "measured"
        batch_kernels = kernels[b * FRAMES:(b + 1) * FRAMES] if cuda_ok else []
        cuda = union((k[1], k[2]) for k in batch_kernels)
        gl = union(spans[b])
        within = "NA"
        if cuda_ok and sequence_ok:
            after = read_starts[b * FRAMES - 1] if b else 0
            within = int(cuda[0][0] >= after and cuda[-1][1] <= read_starts[b * FRAMES])
        result = (
            phase,
            len(batch_kernels) if cuda_ok else "NA",
            per_batch if sequence_ok else "NA",
            len(spans[b]) if qualified else "NA",
            len(covered[b]) if qualified else "NA",
            length(cuda) if cuda_ok else "NA",
            length(gl) if gl else "NA",
            intersection(gl, cuda) if gl and within == 1 else "NA",
        )
        results.append(result)
        emit("batch", b, *result, within)

    # Each total sums the batches that have the value; overlap covers only clean_draws.
    emit("total", "phase", "batches", "batches_with_clean", "gl_draws", "clean_ranges",
         "clean_draws", "cuda_union_ns", "clean_gl_union_ns", "overlap_ns")
    for phase in ("warmup", "measured"):
        group = [r for r in results if r[0] == phase]
        columns = list(zip(*group))
        emit("total", phase, len(group), sum(r[6] != "NA" for r in group),
             *(na_sum(column) for column in columns[2:]))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: screen.py report.sqlite")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    try:
        uri = pathlib.Path(sys.argv[1]).resolve().as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
            screen(db, lambda *row: writer.writerow(row))
    except sqlite3.Error as error:
        # The message names SQLite objects, never the report path.
        sys.exit(f"screen.py: unreadable or unexpected export: {error}")


if __name__ == "__main__":
    main()
