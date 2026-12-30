#!/usr/bin/env python3
"""Independent E03 reducer, written from research/QUEUE.md (not from analyze.py or run.py).
usage: python3 reduce.py ../data/attempt2 > attempt2.json
Reads out/{pilot,restart0..4}.csv[.gz], their .stderr, out/{status,lock}.json and SHA256SUMS."""
import argparse, ctypes, csv, gzip, hashlib, json, os, subprocess, sys, tempfile, collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
M = (1 << 64) - 1
ARMS = ['gfx', 'ptx', 'gp', 'pg', 'dual_gp', 'dual_pg']
COLS = 'block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words'.split(',')
G_ON = set(ARMS) - {'ptx'}
P_ON = set(ARMS) - {'gfx'}

def lib():
    with tempfile.TemporaryDirectory() as tmp:  # nothing built inside the repository; mapping outlives the file
        so = os.path.join(tmp, 'replay.so')
        subprocess.check_call(['cc', '-O3', '-mcpu=native', '-shared', '-fPIC', os.path.join(HERE, 'replay.c'), '-o', so])
        l = ctypes.CDLL(so)
    l.replay32.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    l.replay32.restype = None
    return l

def out(s):
    z = (s + 0x9E3779B97F4A7C15) & M
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return z ^ (z >> 31)

def schedule(r, b):
    """[(arm, seed)] in realised order."""
    key = out((out(42 + r) + b) & M)
    order, state = list(range(6)), key
    for i in range(5, 0, -1):
        j = out(state) % (i + 1)
        state = (state + 0x9E3779B97F4A7C15) & M
        order[i], order[j] = order[j], order[i]
    return [(ARMS[a], out((key + 1 + a) & M) & 0xFFFFFFFF) for a in order]

def load(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', newline='') as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != COLS:
            raise SystemExit(f'{path}: header {rd.fieldnames}')
        rows = []
        for n, row in enumerate(rd, 2):
            if None in row or None in row.values():
                raise SystemExit(f'{path}:{n}: field count')
            for k in COLS:
                if k not in ('arm', 'words'):
                    row[k] = int(row[k])
            row['words'] = [int(w) for w in row['words'].split(':')] if row['words'] else []
            row['at'] = f'{os.path.basename(path)}:{n}'
            rows.append(row)
    return rows

def replay(rows, bad):
    """Check every row's words against the CPU recurrence; returns lane count."""
    jobs = collections.defaultdict(list)   # rounds -> [(start, observed, row, lane)]
    for row in rows:
        a = row['arm']
        if a not in ARMS:
            bad.append(f"{row['at']}: arm {a!r}"); continue
        g, p, w, s = a in G_ON, a in P_ON, row['words'], row['seed']
        if len(w) != g + 32 * p or not 0 <= s < 2**32 or any(not 0 <= x < 2**32 for x in w):
            bad.append(f"{row['at']}: {len(w)} words / range, arm {a}"); continue
        if g:
            jobs[row['gfx_rounds']].append((s ^ 0x80000000, w[0], row['at'], 'gfx'))
        if p:
            for l in range(32):
                jobs[row['ptx_rounds']].append(((s + l) & 0xFFFFFFFF, w[g + l], row['at'], l))
    chunks = []
    for n, js in jobs.items():
        if not 0 < n <= 16 << 24:
            bad.append(f'{js[0][2]}: rounds {n}'); continue
        chunks += [(n, js[i:i+32]) for i in range(0, len(js), 32)]
    l = lib()
    def run(c):
        n, js = c
        buf = (ctypes.c_uint32 * 32)(*[j[0] for j in js])
        l.replay32(buf, n)
        return [f'{j[2]} lane {j[3]}: got {j[1]} want {buf[i]}' for i, j in enumerate(js) if buf[i] != j[1]]
    with ThreadPoolExecutor(4) as ex:
        mism = [m for r in ex.map(run, chunks) for m in r]
    if mism:
        bad.append(f'{len(mism)} word mismatches, first: {mism[:5]}')
    return sum(len(j) for j in jobs.values())

def med2(v):
    """2 * median, exact integer."""
    s = sorted(v); n = len(s)
    return s[(n - 1) // 2] + s[n // 2]

def calibrate(rows, bad):
    """8 gate rows (per side: two seeds x rounds 16, 1024), then 7-row groups (block = doubling
    index; 2 warm-up + 5 measured), ptx first, then gfx."""
    gates, rest = rows[:8], rows[8:]
    checked(rows, bad)
    for arm, col in (('ptx', 'ptx_rounds'), ('gfx', 'gfx_rounds')):
        g = [x for x in gates if x['arm'] == arm]
        if sorted(collections.Counter(x[col] for x in g).items()) != [(16, 2), (1024, 2)] \
                or len({x['seed'] for x in g}) != 2 or len({(x['seed'], x[col]) for x in g}) != 4:
            bad.append(f'pilot gates {arm}: not two seeds x (16, 1024)')
    locked, hist, order = {}, {}, []
    for x in rest:
        if not order or order[-1] != x['arm']:
            order.append(x['arm'])
    if order != ['ptx', 'gfx']:
        bad.append(f'pilot calibration order {order}')
    for arm, col in (('ptx', 'ptx_rounds'), ('gfx', 'gfx_rounds')):
        mine = [x for x in rest if x['arm'] == arm]
        groups = [mine[i:i+7] for i in range(0, len(mine), 7)]
        hist[arm] = []
        for i, g in enumerate(groups):
            n = 16 << i
            if len(g) != 7 or i > 24 or any(x[col] != n or x['block'] != i for x in g):
                bad.append(f'pilot {arm}: malformed group {i}'); break
            m = med2([x['elapsed_ns'] for x in g[2:]]) / 2
            hist[arm].append((n, m))
            inside, last = 8e6 <= m <= 16e6, i == len(groups) - 1
            if inside != last or m > 16e6:
                bad.append(f'pilot {arm}: group {i} median {m} ns vs stop rule'); break
            if inside:
                locked[arm] = n
        if arm not in locked:
            bad.append(f'pilot {arm}: no lock')
    return locked, hist

def checked(rows, bad):
    for x in rows:
        want = (int(x['arm'] in G_ON), 32 * (x['arm'] in P_ON))
        if (x['gfx_checked'], x['ptx_checked']) != want:
            bad.append(f"{x['at']}: checked {x['gfx_checked']},{x['ptx_checked']} want {want}")

def study(r, rows, locked, bad):
    want = [(b, a, s) for b in range(12) for a, s in schedule(r, b)]
    got = [(x['block'], x['arm'], x['seed']) for x in rows]
    if got != want:
        i = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), min(len(got), len(want)))
        bad.append(f'r{r}: schedule differs at row {i} (rows {len(got)}/72): got {got[i:i+1]} want {want[i:i+1]}')
    checked(rows, bad)
    for x in rows:
        a = x['arm']
        for side, on, key in (('gfx', G_ON, 'gfx'), ('ptx', P_ON, 'ptx')):
            if a in on:
                if x[side + '_rounds'] != locked.setdefault(key, x[side + '_rounds']):
                    bad.append(f"{x['at']}: {side}_rounds {x[side+'_rounds']} != locked {locked[key]}")
        if x['elapsed_ns'] <= 0 or x['skew_ns'] < 0 or (not a.startswith('dual') and x['skew_ns']):
            bad.append(f"{x['at']}: elapsed/skew")
        if a.startswith('dual') and x['skew_ns'] > x['elapsed_ns']:
            bad.append(f"{x['at']}: skew > elapsed")

def verdict(rows):
    """Per-restart medians and gates; all comparisons exact on doubled medians."""
    t = {a: [x['elapsed_ns'] for x in rows if x['arm'] == a and 2 <= x['block'] <= 11] for a in ARMS}
    if any(len(v) != 10 for v in t.values()):
        return {'valid': False, 'fail': ['missing measured trials']}
    m = {a: med2(v) for a, v in t.items()}
    P, G = m['ptx'], m['gfx']
    D, S, Sig = max(m['dual_gp'], m['dual_pg']), min(m['gp'], m['pg']), P + G
    skews = [x['skew_ns'] for x in rows if x['arm'].startswith('dual') and x['block'] >= 2]
    fail = []
    if not all(10_000_000 <= v <= 50_000_000 for v in (P, G)): fail.append('P/G outside 5-25ms')
    if max(P, G) > 2 * min(P, G): fail.append('P/G ratio > 2')
    for a in ('gp', 'pg'):
        if 10 * abs(m[a] - Sig) > Sig: fail.append(f'S_{a} off Sigma > 10%')
    if 20 * max(skews) >= min(P, G): fail.append('skew >= 10% min(P,G)')
    return {'valid': not fail, 'fail': fail,
            'median_ms': {a: v / 2e6 for a, v in m.items()},
            'D/S': D / S, 'D/Sigma': D / Sig, 'S_gp/Sigma': m['gp'] / Sig, 'S_pg/Sigma': m['pg'] / Sig,
            'max_skew_ms': max(skews) / 1e6, 'meets': 5 * D <= 4 * S and 5 * D <= 4 * Sig,
            'samples_ns': t, 'skew_ns': skews}

def artifacts(d, bad):
    """Hashes, per-process logs, status and lock."""
    sums = dict(l.split(None, 1)[::-1] for l in Path(d, 'SHA256SUMS').read_text().splitlines() if l)
    for name, want in sums.items():
        with open(os.path.join(d, name.lstrip('*')), 'rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != want:
                bad.append(f'hash mismatch {name}')
    status = json.loads(Path(d, 'out/status.json').read_text())
    names = ['pilot'] + [f'restart{r}' for r in range(5)]
    if not status['complete'] or status['error'] or [p['name'] for p in status['processes']] != names \
            or any(p['exit'] for p in status['processes']):
        bad.append('status.json not a clean complete run')
    mig = all(p[k]['output'].rstrip().endswith('Disabled') for p in status['processes']
              for k in ('clocks_before', 'clocks_after'))
    if not mig:
        bad.append('MIG not recorded Disabled')
    gate_lines = {}
    for n in names:
        lines = Path(d, f'out/{n}.stderr').read_text().splitlines()
        rest = [l for l in lines if not l.startswith(('host: uuid_match=1', 'host: device=', 'host: ext_revision=2 header_revision=2',
                'host: cuda_cc=8.0 ', 'host: queue_family ', 'host: chosen ', 'host: wrong_seed_rejected '))]
        rejected = sorted(l.split('side=')[1] for l in lines if 'wrong_seed_rejected' in l)
        if rest or rejected != ['gfx', 'ptx'] or 'host: uuid_match=1' not in lines:
            bad.append(f'{n}.stderr: unexpected {rest} rejected {rejected}')
        gate_lines[n] = sorted(l for l in lines if 'wrong_seed' not in l)
    if any(v != gate_lines['pilot'] for v in gate_lines.values()):
        bad.append('gate lines differ between processes')
    lock = json.loads(Path(d, 'out/lock.json').read_text())
    return status, lock, len(sums), gate_lines['pilot']

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('attempt')
    d = ap.parse_args().attempt
    bad, res = [], []
    status, lock, nsums, gates = artifacts(d, bad)
    def path(n):
        p = os.path.join(d, 'out', n + '.csv')
        return p if os.path.exists(p) else p + '.gz'
    pilot = load(path('pilot'))
    locked, hist = calibrate(pilot, bad)
    if locked != {'ptx': lock['ptx_rounds'], 'gfx': lock['gfx_rounds']}:
        bad.append(f'lock.json disagrees with pilot: {locked}')
    runs = [load(path(f'restart{r}')) for r in range(5)]
    if [p['rows'] for p in status['processes']] != [len(x) for x in [pilot, *runs]]:
        bad.append('row counts differ from status.json')
    for r, rows in enumerate(runs):
        study(r, rows, locked, bad)
        res.append({'restart': r, **verdict(rows)})
    lanes = replay(pilot + [x for rs in runs for x in rs], bad)
    if bad or not all(v['valid'] for v in res):
        final = 'Inconclusive'
    else:
        k = sum(v['meets'] for v in res)
        final = 'Candidate compression' if k == 5 else 'Criterion not met' if k == 0 else 'Mixed'
    hashes = {n: hashlib.sha256(Path(path(n)).read_bytes()).hexdigest()
              for n in ['pilot'] + [f'restart{r}' for r in range(5)]}
    json.dump({'verdict': final, 'problems': bad[:40], 'n_problems': len(bad), 'sha256sums_entries': nsums,
               'csv_sha256': hashes, 'gate_lines': gates, 'locked': locked, 'calibration_median_ns': hist,
               'rows': {'pilot': len(pilot), 'study': sum(map(len, runs))}, 'lanes_replayed': lanes,
               'restarts': res}, sys.stdout, separators=(',', ':'))
    print()

if __name__ == '__main__':
    main()
