#!/usr/bin/env python3
"""Independent E05 reducer, written from research/BURSTS.md (not from bursts.py).
usage: python3 e05.py ATTEMPT > e05.json      (ATTEMPT holds the archive, checksums and out/)
       python3 e05.py --out OUTDIR            (rows, timing and decisions only; no run records)
Reads only the given directory."""
import collections, csv, datetime, gzip, hashlib, json, os, sys, tarfile

sys.dont_write_bytecode = True
import reduce as R
import e04

ROUNDS, TINY, K = 32768, 16, 12
BACKENDS = e04.BACKENDS
ORDER = [f'{b}/restart{r}' for r in range(5) for b in (BACKENDS if r % 2 == 0 else BACKENDS[::-1])]
DUALS = ('dual_gp', 'dual_pg')


def next_seed(row):
    """rotl32(seed,7) ^ gfx_word ^ ptx_word0 ^ 0x9e3779b9; an absent side contributes nothing."""
    s, w, g = row['seed'], row['words'], row['arm'] in R.G_ON
    v = ((s << 7 | s >> 25) & 0xFFFFFFFF) ^ 0x9E3779B9
    if g:
        v ^= w[0]
    if row['arm'] in R.P_ON:
        v ^= w[int(g)]
    return v


def expected_rows(r, rows):
    """(block, arm, seed, rounds) for all 588 rows; chained seeds use the recorded previous words,
    which replay() verifies independently."""
    want = []
    for b in range(8):
        for arm, seed in R.schedule(r, b):
            for k in range(K):
                if k:
                    i = len(want) - 1
                    prev = rows[i] if i < len(rows) else None
                    ok = prev and len(prev['words']) == (prev['arm'] in R.G_ON) + 32 * (prev['arm'] in R.P_ON)
                    seed = next_seed(prev) if ok else None
                want.append((b, arm, seed, ROUNDS))
    want += [(8, ('gfx', 'ptx')[i % 2], i + 1, TINY) for i in range(12)]
    return want


def check_rows(r, rows, tag, bad):
    want = expected_rows(r, rows)
    got = [(x['block'], x['arm'], x['seed'], x['gfx_rounds'] if x['arm'] in R.G_ON else x['ptx_rounds']) for x in rows]
    if got != want:
        i = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), min(len(got), len(want)))
        bad.append(f'{tag}: row {i} of {len(got)}/{len(want)}: got {got[i:i+1]} want {want[i:i+1]}')
    R.checked(rows, bad)
    for x in rows:
        n = TINY if x['block'] == 8 else ROUNDS
        dual = x['arm'] in DUALS
        if (x['gfx_rounds'], x['ptx_rounds']) != (n, n):
            bad.append(f"{tag} {x['at']}: round fields {x['gfx_rounds']},{x['ptx_rounds']}")
        if x['elapsed_ns'] <= 0 or not 0 <= x['skew_ns'] <= x['elapsed_ns'] or dual != bool(x['skew_ns']):
            bad.append(f"{tag} {x['at']}: elapsed {x['elapsed_ns']} skew {x['skew_ns']}")


def check_timing(path, rows, tag, bad):
    """One bracket per row, containing elapsed_ns, never overlapping the previous one (online protocol)."""
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', newline='') as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != ['index', 'block', 'arm', 'before_ns', 'after_ns']:
            bad.append(f'{tag}: timing header {rd.fieldnames}')
            return None
        t = [(int(x['index']), int(x['block']), x['arm'], int(x['before_ns']), int(x['after_ns'])) for x in rd]
    base = t[0][0] if t else 0
    if len(t) != len(rows) or base not in (0, 1) or [x[0] for x in t] != list(range(base, base + len(t))):
        bad.append(f'{tag}: timing rows {len(t)}/{len(rows)} or index not consecutive from 0/1')
        return None
    prev = None
    for row, (i, block, arm, before, after) in zip(rows, t):
        if (block, arm) != (row['block'], row['arm']) or after - before < row['elapsed_ns'] \
                or (prev is not None and before < prev):
            bad.append(f'{tag}: timing index {i} mismatched, shorter than elapsed_ns, or overlapping')
        prev = after
    return [(x[3], x[4]) for x in t]


def process(rows, times):
    """Exact decisions on integers / doubled medians."""
    measured = [i for i, x in enumerate(rows) if 2 <= x['block'] <= 7]
    el = {a: [rows[i]['elapsed_ns'] for i in measured if rows[i]['arm'] == a] for a in R.ARMS}
    T = {a: [] for a in R.ARMS}
    for start in range(0, 576, K):
        if 2 <= rows[start]['block'] <= 7:
            T[rows[start]['arm']].append(times[start + K - 1][1] - times[start][0])
    tiny = {a: [x['elapsed_ns'] for x in rows if x['block'] == 8 and x['arm'] == a] for a in ('gfx', 'ptx')}
    if any(len(el[a]) != 72 or len(T[a]) != 6 for a in R.ARMS) or any(len(v) != 6 for v in tiny.values()):
        return None
    m = {a: R.med2(v) for a, v in el.items()}           # doubled ns
    t = {a: R.med2(v) for a, v in T.items()}            # doubled ns, whole burst
    G, P = m['gfx'], m['ptx']
    slow, serial, Sig = max(m[a] for a in DUALS), min(m['gp'], m['pg']), G + P
    skew = {}
    for a in DUALS:
        s = [rows[i]['skew_ns'] for i in measured if rows[i]['arm'] == a]
        skew[a] = {'within': sum(20 * v < min(G, P) for v in s), 'max_ns': max(s), 'median_ns': R.med2(s) / 2}
    g0, p0 = R.med2(tiny['gfx']), R.med2(tiny['ptx'])
    return {
        'turnover_ms': {a: v / 2 / (K - 1) / 1e6 for a, v in t.items()},
        'burst_ns': T,
        'fast_turnover': all(t[a] < 2 * (K - 1) * 2_000_000 for a in DUALS),
        'median_elapsed_ns': {a: v / 2 for a, v in m.items()},
        'compression': 5 * slow <= 4 * serial and 5 * slow <= 4 * Sig,
        'dual/serial': slow / serial, 'dual/sum': slow / Sig,
        'gp/sum': m['gp'] / Sig, 'pg/sum': m['pg'] / Sig,
        'skew': skew, 'skew_gate': all(v['within'] >= 69 for v in skew.values()),
        'tiny_ns': {'g0': g0 / 2, 'p0': p0 / 2},
        'compression_after_overhead': 5 * slow <= 4 * (Sig - g0 - p0),
    }


def decide(valid, procs):
    """Per-backend criterion counts and permitted result; no claim from an invalid criterion."""
    res = {}
    for b in BACKENDS:
        ps = procs[b]
        ok = valid[b] and len(ps) == 5 and all(ps)
        skew = ok and all(p['skew_gate'] for p in ps)
        turn = sum(p['fast_turnover'] for p in ps) if ok else None
        comp = sum(p['compression'] for p in ps) if skew else None
        if not ok:
            result = 'Inconclusive'
        elif turn == 5:
            result = 'Combined' if comp == 5 else 'Primary positive'
        else:
            result = 'Counts only'
        res[b] = {'valid': ok, 'fast_turnover_restarts': turn, 'skew_gate': skew if ok else None,
                  'compression_restarts': comp, 'compression': 'Inconclusive' if comp is None else f'{comp}/5',
                  'result': result}
    return res


def artifacts(attempt, shared, bad):
    """Run-complete and source/binary hash records are shared gates; argv, per-file hashes and clock
    records are per backend. Record layout assumed to follow E04."""
    out = os.path.join(attempt, 'out')
    listed = e04.sums(os.path.join(attempt, 'SHA256SUMS'))
    shared += [f'SHA256SUMS mismatch {n}' for n, h in listed.items() if e04.sha(os.path.join(attempt, n)) != h]
    manifest = e04.sums(os.path.join(attempt, 'manifest.sha256'))
    with tarfile.open(os.path.join(attempt, 'source.tar.gz')) as tar:
        archived = {m.name.removeprefix('./'): hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                    for m in tar.getmembers() if m.isfile()}
    if {n: h for n, h in archived.items() if n != 'manifest.sha256'} != manifest:
        shared.append('source.tar.gz members differ from manifest.sha256')
    if archived.get('BURSTS.md') != e04.sha(os.path.join(attempt, 'BURSTS.submitted.md')):
        shared.append('archived BURSTS.md differs from BURSTS.submitted.md')
    with open(os.path.join(out, 'provenance.json')) as f:
        prov = json.load(f)['sha256']
    built = e04.sums(os.path.join(attempt, 'build.sha256'))
    for n, h in [*manifest.items(), *built.items()]:
        if prov.get(n, h) != h:
            shared.append(f'provenance hash differs: {n}')
    for n in ('host', 'kernel.ptx', 'chain.frag.spv', 'quad.vert.spv'):
        if n not in prov:
            shared.append(f'provenance lacks {n}')
    with open(os.path.join(out, 'status.json')) as f:
        status = json.load(f)
    procs = status['processes']
    if not status['complete'] or status['error'] or [p['name'] for p in procs] != ORDER:
        shared.append(f"status: incomplete, error or process order {[p['name'] for p in procs]}")
    stamps = []
    for p in procs:
        base = os.path.join(out, p['name'])
        backend = p['name'].split('/')[0]
        if backend not in BACKENDS:
            continue  # already a shared order failure
        if p['exit'] or p['rows'] != 588:
            shared.append(f"status {p['name']}: exit {p['exit']} rows {p['rows']}")
        if p['argv'] != ['./host', str(ROUNDS), str(ROUNDS)] + ['--native'] * (backend == 'native'):
            bad[backend].append(f"status {p['name']}: argv {p['argv']}")
        for key, ext in (('csv_sha256', '.csv'), ('stderr_sha256', '.stderr'), ('timing_sha256', '.timing.csv')):
            if key in p and p[key] != e04.sha(base + ext):
                bad[backend].append(f"status {p['name']}: {key}")
        for when in ('clocks_before', 'clocks_after'):
            header, values = p[when]['output'].strip().splitlines()
            rec = dict(zip(header.split(', '), values.split(', ')))
            if p[when]['exit'] or rec['mig.mode.current'] != 'Disabled':
                bad[backend].append(f"status {p['name']} {when}: {values}")
            stamps.append(datetime.datetime.strptime(rec['timestamp'], '%Y/%m/%d %H:%M:%S.%f'))
    if stamps != sorted(stamps):
        shared.append('clock record timestamps out of process order')
    with open(os.path.join(attempt, 'job.log')) as f:
        if 'env CUDA_LAUNCH_BLOCKING: unset' not in f.read().splitlines():
            bad['native'].append('job.log does not record CUDA_LAUNCH_BLOCKING unset')
    return {'sha256sums_entries': len(listed), 'sha256sums_sha256': e04.sha(os.path.join(attempt, 'SHA256SUMS'))}


def analyze(out, shared, bad):
    """`shared` failures invalidate both backends, `bad[backend]` only that one."""
    procs = {b: [] for b in BACKENDS}
    gates, idents, lanes = {}, {}, 0
    for b in BACKENDS:
        everything = []
        for r in range(5):
            tag = f'{b}/restart{r}'
            try:
                gates[tag], ident = e04.log(out, b, f'restart{r}', bad[b])
                idents.setdefault(b, set()).update(ident)
                rows = R.load(e04.path(out, b, f'restart{r}'))
                tp = os.path.join(out, b, f'restart{r}.timing.csv')
                times = check_timing(tp if os.path.exists(tp) else tp + '.gz', rows, tag, bad[b])
            except FileNotFoundError as e:
                bad[b].append(f'missing {os.path.basename(e.filename)} for {tag}')
                procs[b].append(None)
                continue
            check_rows(r, rows, tag, bad[b])
            everything += rows
            p = process(rows, times) if times and len(rows) == 588 else None
            if p is None:
                bad[b].append(f'{tag}: incomplete, no statistics')
            procs[b].append(p and {'r': r, **p})
        lanes += R.replay(everything, bad[b])
    if len({tuple(v) for v in gates.values()}) > 1:
        shared.append('device/queue gate lines differ between processes')
    res = decide({b: not (shared or bad[b]) for b in BACKENDS}, procs)
    # reported only: larger over smaller solo median of each pair
    cross = [e and n and {'r': r, **{a: max(x) / min(x) for a in ('gfx', 'ptx')
                                     for x in [(e['median_elapsed_ns'][a], n['median_elapsed_ns'][a])]}}
             for r, (e, n) in enumerate(zip(procs['embedded'], procs['native']))]
    return {'backends': res, 'cross_backend_solo_ratio': cross, 'problems': {'shared': shared[:20], **{b: v[:20] for b, v in bad.items()}},
            'n_problems': len(shared) + sum(map(len, bad.values())), 'lanes_replayed': lanes,
            'gate_lines': next(iter(gates.values()), None),
            'backend_lines': {b: sorted(v) for b, v in idents.items()}, 'processes': procs}


if __name__ == '__main__':
    args = sys.argv[1:]
    shared, bad, meta = [], {b: [] for b in BACKENDS}, {}
    if len(args) == 2 and args[0] == '--out':
        out = args[1]
    elif len(args) == 1:
        meta, out = artifacts(args[0], shared, bad), os.path.join(args[0], 'out')
    else:
        sys.exit(__doc__)
    json.dump({**analyze(out, shared, bad), **meta}, sys.stdout, separators=(',', ':'))
    print()
