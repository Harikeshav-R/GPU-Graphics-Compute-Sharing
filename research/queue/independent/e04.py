#!/usr/bin/env python3
"""Independent E04 check, written from research/LAUNCH.md and the E03 procedure (not compare.py).
usage: python3 e04.py ATTEMPT > e04-attempt1.json
Reads only ATTEMPT (sources from its archive, never the live tree).
ATTEMPT holds SHA256SUMS, source.tar.gz, manifest.sha256, job.log, LAUNCH.submitted.md and
out/{status,provenance}.json, out/{embedded,native}/{conditioning,restart0..4}.{csv[.gz],stderr}."""
import collections, datetime, hashlib, json, os, sys, tarfile

sys.dont_write_bytecode = True  # keep __pycache__ out of the repository
import reduce as R

ROUNDS = 1 << 20
BACKENDS = ('embedded', 'native')
COMMON = ('host: ext_revision=2 header_revision=2', 'host: uuid_match=1', 'host: device=', 'host: cuda_cc=8.0 ',
          'host: queue_family ', 'host: chosen ')
BACKEND_LINE = {
    'embedded': 'host: backend=embedded launch=VK_NV_cuda_kernel_launch module=kernel.ptx function=chain '
                'output=host_coherent wait=fence',
    'native': 'host: backend=native context=primary ',
}


def path(out, backend, name):
    p = os.path.join(out, backend, name + '.csv')
    return p if os.path.exists(p) else p + '.gz'


def log(out, backend, name, bad):
    """Check one stderr; return the device/queue gate lines."""
    tag = f'{backend}/{name}.stderr'
    with open(os.path.join(out, backend, name + '.stderr')) as f:
        lines = f.read().splitlines()
    gates = [x for x in lines if x.startswith(COMMON)]
    ident = [x for x in lines if x.startswith('host: backend=')]
    rejected = sorted(x for x in lines if x.startswith('host: wrong_seed_rejected '))
    other = [x for x in lines if x not in gates and x not in ident and x not in rejected]
    if other:
        bad.append(f'{tag}: unexpected {other[:3]}')
    if rejected != ['host: wrong_seed_rejected side=gfx', 'host: wrong_seed_rejected side=ptx']:
        bad.append(f'{tag}: wrong-seed rejection {rejected}')
    for prefix in COMMON:
        if not any(x.startswith(prefix) for x in gates):
            bad.append(f'{tag}: missing {prefix!r}')
    ok = len(ident) == 1 and ident[0].startswith(BACKEND_LINE[backend])
    if ok and backend == 'native':
        kv = dict(t.split('=', 1) for t in ident[0].split()[1:])
        ok = (int(kv.get('stream_flags', '0'), 16) & 1 and kv.get('module') == 'kernel.ptx'
              and kv.get('function') == 'chain' and kv.get('output') == 'mapped_pinned_host' and kv.get('wait') == 'poll')
    elif ok:
        ok = ident[0] == BACKEND_LINE[backend]
    if not ok:
        bad.append(f'{tag}: backend identity {ident}')
    return sorted(gates), ident


def fixed_rows(rows, r, blocks, tag, bad):
    """Rows in the preregistered order, both round columns 2^20, checked counts, timing sanity."""
    want = [(b, a, s) for b in range(blocks) for a, s in R.schedule(r, b)]
    got = [(x['block'], x['arm'], x['seed']) for x in rows]
    if got != want:
        i = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), min(len(got), len(want)))
        bad.append(f'{tag}: schedule row {i} ({len(got)}/{len(want)}): got {got[i:i+1]} want {want[i:i+1]}')
    R.checked(rows, bad)
    for x in rows:
        dual = x['arm'].startswith('dual')
        if (x['gfx_rounds'], x['ptx_rounds']) != (ROUNDS, ROUNDS):
            bad.append(f"{tag} {x['at']}: rounds {x['gfx_rounds']},{x['ptx_rounds']}")
        if x['elapsed_ns'] <= 0 or not 0 <= x['skew_ns'] <= x['elapsed_ns'] or (not dual and x['skew_ns']) \
                or (dual and not x['skew_ns']):
            bad.append(f"{tag} {x['at']}: elapsed {x['elapsed_ns']} skew {x['skew_ns']}")


def controls(rows, tag, bad):
    """Eight rows: each side alone x two seeds x round counts 16 and 1024."""
    R.checked(rows, bad)
    for arm, col in (('gfx', 'gfx_rounds'), ('ptx', 'ptx_rounds')):
        g = [x for x in rows if x['arm'] == arm]
        if len(rows) != 8 or len({x['seed'] for x in g}) != 2 \
                or sorted(collections.Counter(x[col] for x in g).items()) != [(16, 2), (1024, 2)] \
                or len({(x['seed'], x[col]) for x in g}) != 4:
            bad.append(f'{tag}: controls for {arm} are not two seeds x (16, 1024)')


def process(rows):
    """Medians (doubled, exact integers), E03 per-process gates and the class."""
    t = {a: [x['elapsed_ns'] for x in rows if x['arm'] == a and x['block'] >= 2] for a in R.ARMS}
    if any(len(v) != 10 for v in t.values()):
        return None, {'fail': ['missing measured trials']}
    m = {a: R.med2(v) for a, v in t.items()}
    G, P = m['gfx'], m['ptx']
    Sig, serial, dual = G + P, (m['gp'], m['pg']), (m['dual_gp'], m['dual_pg'])
    skews = [x['skew_ns'] for x in rows if x['arm'].startswith('dual') and x['block'] >= 2]
    fail = []
    if not all(10_000_000 <= v <= 50_000_000 for v in (G, P)):
        fail.append('G/P outside 5-25 ms')
    if max(G, P) > 2 * min(G, P):
        fail.append('max/min > 2')
    fail += [f'{a} off G+P by > 10%' for a in ('gp', 'pg') if 10 * abs(m[a] - Sig) > Sig]
    if 20 * max(skews) >= min(G, P):
        fail.append('skew >= 10% min(G,P)')
    compresses = 5 * max(dual) <= 4 * min(serial) and 5 * max(dual) <= 4 * Sig
    near = 20 * min(dual) >= 19 * max(serial) and 20 * min(dual) >= 19 * Sig
    return m, {'fail': fail, 'class': 'compresses' if compresses else 'near_serial_or_worse' if near else 'intermediate',
               'median_ns': {a: v / 2 for a, v in m.items()}, 'maxD/minS': max(dual) / min(serial),
               'maxD/Sigma': max(dual) / Sig, 'minD/maxS': min(dual) / max(serial), 'minD/Sigma': min(dual) / Sig,
               'gp/Sigma': m['gp'] / Sig, 'pg/Sigma': m['pg'] / Sig, 'max_skew_ns': max(skews),
               'max/min_solo': max(G, P) / min(G, P)}


def outcome(valid, classes):
    emb, nat = classes['embedded'], classes['native']
    if not valid:
        return 'Inconclusive'
    if all(c == 'compresses' for c in emb):
        if all(c == 'near_serial_or_worse' for c in nat):
            return 'Candidate launch-path contrast'
        if all(c == 'compresses' for c in nat):
            return 'Both compress'
        if all(c == 'intermediate' for c in nat):
            return 'Native intermediate'
        return 'Mixed'
    return 'Embedded not replicated' if 'compresses' not in emb else 'Mixed'


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def sums(p):
    with open(p) as f:
        return {x.split(None, 1)[1].lstrip('*'): x.split()[0] for x in f.read().splitlines() if x}


def artifacts(attempt, bad):
    """Checksums, provenance, process order/exit/rows/hashes, clock and MIG records, job log."""
    out = os.path.join(attempt, 'out')
    listed = sums(os.path.join(attempt, 'SHA256SUMS'))
    bad += [f'SHA256SUMS mismatch {n}' for n, h in listed.items() if sha(os.path.join(attempt, n)) != h]
    with open(os.path.join(out, 'status.json')) as f:
        status = json.load(f)
    with open(os.path.join(out, 'provenance.json')) as f:
        prov = json.load(f)
    manifest = sums(os.path.join(attempt, 'manifest.sha256'))
    bad += [f'provenance/manifest hash differ {n}' for n, h in manifest.items() if prov['sha256'].get(n, h) != h]
    with tarfile.open(os.path.join(attempt, 'source.tar.gz')) as tar:
        archived = {m.name.removeprefix('./'): hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                    for m in tar.getmembers() if m.isfile()}
    if {n: h for n, h in archived.items() if n != 'manifest.sha256'} != manifest:
        bad.append('source.tar.gz members differ from manifest.sha256')
    if archived.get('LAUNCH.md') != sha(os.path.join(attempt, 'LAUNCH.submitted.md')):
        bad.append('archived LAUNCH.md differs from LAUNCH.submitted.md')
    order = [f'{b}/conditioning' for b in BACKENDS] + \
        [f'{b}/restart{r}' for r in range(5) for b in (BACKENDS if r % 2 == 0 else BACKENDS[::-1])]
    procs = status['processes']
    if not status['complete'] or status['error'] or [p['name'] for p in procs] != order:
        bad.append('status: incomplete, error or wrong process order')
    stamps, clocks = [], {}
    for p in procs:
        base = os.path.join(out, p['name'])
        argv = ['./host', str(ROUNDS), str(ROUNDS)] + (['--native'] if p['name'].startswith('native/') else [])
        if p['exit'] or p['argv'] != argv or p['rows'] != (20 if 'conditioning' in p['name'] else 72) \
                or p['csv_sha256'] != sha(base + '.csv') or p['stderr_sha256'] != sha(base + '.stderr'):
            bad.append(f"status {p['name']}: exit/argv/rows/hash")
        for when in ('clocks_before', 'clocks_after'):
            header, values = p[when]['output'].strip().splitlines()
            rec = dict(zip(header.split(', '), values.split(', ')))
            if p[when]['exit'] or rec['mig.mode.current'] != 'Disabled':
                bad.append(f"status {p['name']} {when}: {values}")
            stamps.append(datetime.datetime.strptime(rec['timestamp'], '%Y/%m/%d %H:%M:%S.%f'))
            clocks[f"{p['name']} {when[7:]}"] = rec['clocks.current.sm [MHz]']
    seconds = (stamps[-1] - stamps[0]).total_seconds()
    if stamps != sorted(stamps) or seconds >= 240:
        bad.append(f'process timestamps unordered or {seconds} s')
    with open(os.path.join(attempt, 'job.log')) as f:
        log_lines = f.read().splitlines()
    for need in ('env CUDA_LAUNCH_BLOCKING: unset', 'env CUDA_MPS_PIPE_DIRECTORY: unset', 'compare.py exit: 0'):
        if need not in log_lines:
            bad.append(f'job.log lacks {need!r}')
    return {'sha256sums_entries': len(listed), 'sha256sums_sha256': sha(os.path.join(attempt, 'SHA256SUMS')),
            'launch_md_sha256': sha(os.path.join(attempt, 'LAUNCH.submitted.md')),
            'run_seconds': seconds, 'sm_clock': clocks}


def analyze(out, bad=None):
    bad = [] if bad is None else bad
    everything, gates, idents = [], {}, collections.defaultdict(set)
    procs = {b: [] for b in BACKENDS}
    medians, cross = {}, []
    for b in BACKENDS:
        for name in ['conditioning'] + [f'restart{r}' for r in range(5)]:
            gates[f'{b}/{name}'], ident = log(out, b, name, bad)
            idents[b].update(ident)
            rows = R.load(path(out, b, name))
            everything += rows
            tag = f'{b}/{name}'
            if name == 'conditioning':
                controls(rows[:8], tag, bad)
                fixed_rows(rows[8:], 0, 2, tag, bad)
                continue
            r = int(name[-1])
            fixed_rows(rows, r, 12, tag, bad)
            medians[b, r], res = process(rows)
            procs[b].append({'r': r, **res})
    if len({tuple(v) for v in gates.values()}) != 1:
        bad.append('device/queue gate lines differ between processes')
    for r in range(5):
        e, n = medians['embedded', r], medians['native', r]
        if e is None or n is None:
            continue
        row = {'r': r}
        for side in ('gfx', 'ptx'):
            hi, lo = max(e[side], n[side]), min(e[side], n[side])
            row[side] = hi / lo
            if 10 * hi > 11 * lo:
                bad.append(f'pair {r}: {side} cross-backend ratio {hi/lo:.4f} > 1.10')
        cross.append(row)
    lanes = R.replay(everything, bad)
    valid = not bad and not any(p['fail'] for v in procs.values() for p in v)
    return {'verdict': outcome(valid, {b: [p.get('class') for p in v] for b, v in procs.items()}),
            'problems': bad[:40], 'n_problems': len(bad), 'rows': len(everything), 'lanes_replayed': lanes,
            'gate_lines': next(iter(gates.values())), 'backend_lines': {b: sorted(v) for b, v in idents.items()},
            'cross_backend_solo_ratio': cross, 'processes': procs}


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    problems = []
    meta = artifacts(sys.argv[1], problems)
    res = analyze(os.path.join(sys.argv[1], 'out'), problems)
    json.dump({**res, **meta}, sys.stdout, separators=(',', ':'))
    print()
