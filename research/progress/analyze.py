"""Validate and score E02 CUDA checkpoint samples: python3 analyze.py samples.csv.gz

Checkpoint times share one GPU globaltimer within a trial. GL and host durations
use other clocks and are only compared as durations. Gaps, spans and shared bins
describe the timestamps; none of them proves a cause or simultaneous execution.
"""
import csv
import gzip
import itertools
import json
import operator
import statistics
import sys
import zlib

RESTARTS, BATCHES, WARMUPS, SAMPLES = 5, 12, 2, 8193
FIELDS = ("restart,batch,arm,seed,host_ns,gl_ns,cuda_ns,peer_ns,delay_ns,t0,sm0,t1,sm1,"
          "c_done_ns,g_done_ns").split(",")
# arm: (CUDA checkpoint series, has gl_ns, has peer_ns, has delay_ns)
ARMS = {
    "solo": (1, False, False, False),
    "gl": (0, True, False, False),
    "gc": (1, True, False, False),
    "cg": (1, True, False, False),
    "low": (1, True, False, True),
    "mid": (1, True, False, True),
    "high": (1, True, False, True),
    "process": (2, False, True, True),
    "streams": (2, False, False, False),
}
# c_done_ns and g_done_ns: host start to receipt of each side's DONE line.
DURATIONS = ("host_ns", "gl_ns", "cuda_ns", "peer_ns", "delay_ns", "c_done_ns", "g_done_ns")
ASYNC_GL_ARMS = ("low", "mid", "high")
THRESHOLDS_US = (25, 100, 500)
BIN_NS = 100_000
BRACKET_MARGIN_NS = 100_000
# Interpretation criteria fixed in ../PROGRESS.md before collection; all bounds are strict.
STREAMS_SHARED_ABOVE, PROCESS_SHARED_BELOW = 0.8, 0.2
SOLO_SPACING_BELOW_NS = 25_000
# probe.cu's all-ones fill: a value it never overwrote.
UNWRITTEN_TIME, UNWRITTEN_SM = 2**64 - 1, 2**32 - 1


def integers(text, name):
    tokens = text.split(" ")
    if not (text.isascii() and all(map(str.isdigit, tokens))):
        raise ValueError(f"{name}: expected unsigned decimal integers")
    return list(map(int, tokens))


def integer(text, name):
    if not (text.isascii() and text.isdigit()):
        raise ValueError(f"{name}: expected an unsigned decimal integer")
    return int(text)


def score_series(times, sms):
    """Metrics of one chain. A gap is an adjacent difference at or above a threshold."""
    deltas = list(map(operator.sub, itertools.islice(times, 1, None), times))
    if min(deltas) < 0:
        raise ValueError("nonmonotonic checkpoint times")
    # Times are nondecreasing here, so an unwritten one can only be at the end.
    if times[-1] >= UNWRITTEN_TIME:
        raise ValueError("missing checkpoint time")
    if times[-1] == times[0]:
        raise ValueError("zero-span chain")
    if UNWRITTEN_SM in sms:
        raise ValueError("missing SM id")
    metrics = {
        "span_ns": times[-1] - times[0],
        "max_gap_ns": max(deltas),
        "median_delta_ns": statistics.median(deltas),
        # Ties are skipped; this is an observed spacing, not the timer's resolution.
        "min_positive_delta_ns": min(filter(None, deltas)),
        "sm_changes": sum(map(operator.ne, itertools.islice(sms, 1, None), sms)),
    }
    for us in THRESHOLDS_US:
        gaps = [delta for delta in deltas if delta >= us * 1000]
        metrics[f"gaps_ge_{us}us"] = len(gaps)
        metrics[f"gap_ns_ge_{us}us"] = sum(gaps)
    return metrics


def overlap(first, second):
    """Compare intersecting spans with full bins in which both chains completed a segment."""
    low, high = max(first[0], second[0]), min(first[-1], second[-1])
    # Bins [k*BIN_NS, (k+1)*BIN_NS) lying wholly inside both spans.
    start, stop = (low + BIN_NS - 1) // BIN_NS, high // BIN_NS
    full = max(0, stop - start)
    # The first sample opens the chain; only later samples mark completed work.
    a, b = ({t // BIN_NS for t in itertools.islice(times, 1, None)} for times in (first, second))
    both = sum(start <= k < stop for k in a & b)
    return {
        "intersect_ns": max(0, high - low),
        "full_bins": full,
        "both_progress_bins": both,
        "both_progress_fraction": both / full if full else None,
    }


def parse_row(row, samples):
    if len(row) != len(FIELDS):
        raise ValueError(f"expected {len(FIELDS)} fields, got {len(row)}")
    raw = dict(zip(FIELDS, row))
    arm = raw["arm"]
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    count, has_gl, has_peer, has_delay = ARMS[arm]
    restart, batch = integer(raw["restart"], "restart"), integer(raw["batch"], "batch")
    if restart >= RESTARTS or batch >= BATCHES:
        raise ValueError(f"restart {restart} or batch {batch} out of range")
    trial = {"seed": integer(raw["seed"], "seed")}
    cuda = count > 0
    for name, present in zip(DURATIONS, (True, has_gl, cuda, has_peer, has_delay, cuda, has_gl)):
        trial[name] = integer(raw[name], name)
        if (trial[name] > 0) != present:
            raise ValueError(f"{name} must be {'positive' if present else '0'} for {arm}")
    for name in ("c_done_ns", "g_done_ns"):
        if trial[name] > trial["host_ns"]:
            raise ValueError(f"{name} exceeds host_ns")

    chains = []
    trial["series"] = []
    for index in range(2):
        t, sm = f"t{index}", f"sm{index}"
        if index >= count:
            if raw[t] or raw[sm]:
                raise ValueError(f"{t}/{sm} must be empty for {arm}")
            continue
        times, sms = integers(raw[t], t), integers(raw[sm], sm)
        if len(times) != samples or len(sms) != samples:
            raise ValueError(f"{t}/{sm}: expected {samples} samples, got {len(times)}/{len(sms)}")
        chains.append(times)
        trial["series"].append(score_series(times, sms))
    # Each chain is monotonic, so its first sample is its earliest.
    if chains and min(times[0] for times in chains) != 0:
        raise ValueError("checkpoint times are not relative to the earliest sample")
    if count == 2:
        trial["overlap"] = overlap(*chains)
    return (restart, batch, arm), trial


def read_trials(path, samples=SAMPLES):
    """Return {(restart, batch, arm): scored trial}, requiring exact coverage."""
    csv.field_size_limit(1 << 24)
    trials, seeds = {}, set()
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != FIELDS:
            raise ValueError("unexpected CSV header")
        for number, row in enumerate(reader, 2):
            try:
                key, trial = parse_row(row, samples)
                if key in trials:
                    raise ValueError(f"duplicate trial {key}")
                if trial["seed"] in seeds:
                    raise ValueError(f"duplicate seed {trial['seed']}")
            except ValueError as error:
                raise ValueError(f"row {number}: {error}") from None
            trials[key] = trial
            seeds.add(trial["seed"])
    missing = [key for key in itertools.product(range(RESTARTS), range(BATCHES), ARMS)
               if key not in trials]
    if missing:
        raise ValueError(f"{len(missing)} missing trials, first {missing[0]}")
    return trials


def medians(records):
    result = {}
    for name in records[0]:
        values = [record[name] for record in records if record[name] is not None]
        result[name] = statistics.median(values) if values else None
    return result


def nominally_bracketed(trial):
    """Host receipt times suggest CUDA began before GL release and outlasted GL.

    An empirical diagnostic mixing host and GPU durations, not a certified clock bound.
    """
    span = trial["series"][0]["span_ns"]
    return (trial["c_done_ns"] - span + BRACKET_MARGIN_NS <= trial["delay_ns"]
            and trial["g_done_ns"] + BRACKET_MARGIN_NS <= span)


def summarize(group):
    summary = {"n": len(group)}
    summary.update(medians([{name: trial[name] for name in DURATIONS} for trial in group]))
    summary["series"] = [medians(chain) for chain in zip(*(trial["series"] for trial in group))]
    if "overlap" in group[0]:
        summary["overlap"] = medians([trial["overlap"] for trial in group])
        # Medians skip undefined fractions, so missing coverage is counted separately.
        summary["overlap"]["uncovered_pairs"] = sum(
            not trial["overlap"]["full_bins"] for trial in group)
    return summary


def restart_flags(arms, restart):
    """Control qualification and dose signature of one restart's medians, judged separately."""
    streams, process = (arms[arm][restart]["overlap"] for arm in ("streams", "process"))
    qualified = (not streams["uncovered_pairs"] and not process["uncovered_pairs"]
                 and streams["both_progress_fraction"] > STREAMS_SHARED_ABOVE
                 and process["both_progress_fraction"] < PROCESS_SHARED_BELOW)
    solo, gc, cg, low, mid, high = (
        arms[arm][restart]["series"][0] for arm in ("solo", "gc", "cg", "low", "mid", "high"))
    gap = "gap_ns_ge_100us"
    signature = (high[gap] > mid[gap] > low[gap]
                 and high[gap] > max(solo[gap], gc[gap], cg[gap])
                 and solo["median_delta_ns"] < SOLO_SPACING_BELOW_NS)
    return {"calibration_qualified": qualified, "dose_signature": signature}


def contrast(arms, restart):
    """Within-restart differences of medians, plus durations relative to solo GL."""
    def flat(arm):
        summary = arms[arm][restart]
        return {"host_ns": summary["host_ns"], "cuda_ns": summary["cuda_ns"], **summary["series"][0]}

    high, solo = flat("high"), flat("solo")
    result = {}
    for name, other in (("solo", solo), ("mid", flat("mid")), ("low", flat("low"))):
        result[f"high_minus_{name}"] = {key: high[key] - other[key] for key in high}
    gl_solo = arms["gl"][restart]["gl_ns"]
    result["over_gl_solo_gl_ns"] = {
        "high_gl_ns": arms["high"][restart]["gl_ns"] / gl_solo,
        "high_max_gap_ns": high["max_gap_ns"] / gl_solo,
        "high_gap_ns_ge_100us": high["gap_ns_ge_100us"] / gl_solo,
        "high_minus_solo_span_ns": (high["span_ns"] - solo["span_ns"]) / gl_solo,
    }
    return result


def report(trials):
    arms = {arm: {} for arm in ARMS}
    for arm, restart in itertools.product(ARMS, range(RESTARTS)):
        group = [trials[restart, batch, arm] for batch in range(WARMUPS, BATCHES)]
        arms[arm][restart] = summarize(group)
        if arm in ASYNC_GL_ARMS:
            arms[arm][restart]["nominally_bracketed"] = sum(map(nominally_bracketed, group))
    measured = sum(batch >= WARMUPS for _, batch, _ in trials)
    return {
        "note": "Medians over measured batches. Gaps and shared bins are not proof of "
                "preemption or of simultaneous execution. nominally_bracketed counts measured "
                "batches as an empirical diagnostic only, not a certified clock bound; "
                "no batch is filtered on it.",
        "counts": {"rows": len(trials), "warmup_rows": len(trials) - measured,
                   "measured_rows": measured},
        "bin_ns": BIN_NS,
        "arms": arms,
        "high_contrasts": {restart: contrast(arms, restart) for restart in range(RESTARTS)},
        "restart_flags": {restart: restart_flags(arms, restart) for restart in range(RESTARTS)},
    }


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: analyze.py samples.csv.gz")
    try:
        trials = read_trials(sys.argv[1])
    except (OSError, EOFError, ValueError, csv.Error, zlib.error) as error:
        sys.exit(f"analyze.py: {error}")
    json.dump(report(trials), sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
