"""E02: run from a private baseline build directory, with PYTHONPATH=."""
import csv
import gzip
import random
import select
import sys
import time

from pair import expect, launch


GL_ROUNDS = {'gl': 49300, 'gc': 49300, 'cg': 49300, 'high': 49300, 'mid': 12325, 'low': 1}
ARMS = ('solo', 'gl', 'gc', 'cg', 'low', 'mid', 'high', 'process', 'streams')


def samples(proc):
    fields = proc.stdout.readline().split()
    if len(fields) != 1 + 2 * 8193 or fields[0] != 'S':
        raise RuntimeError('incomplete CUDA series')
    return list(map(int, fields[1::2])), ' '.join(fields[2::2])


def trial(workers, arm, seed):
    # Both CUDA processes and GL stay alive, including in solo trials.
    active = [] if arm == 'gl' else ['cuda']
    if arm in GL_ROUNDS:
        active.append('gl')
    if arm == 'gc':
        active.reverse()
    if arm == 'process':
        active.append('peer')
    for name in active:
        if name == 'gl':
            command = (seed, GL_ROUNDS[arm], 0)  # always the 128-strip variant
        else:
            command = (seed + (name == 'peer'), 512, int(arm == 'streams'))
        print(*command, file=workers[name].stdin)
    for name in active:
        expect(workers[name], 'ARMED')

    serial = arm in ('gc', 'cg')
    ns = dict.fromkeys(workers, 0)
    received = dict.fromkeys(workers, 0)
    pending = {workers[name].stdout: name for name in active}
    delay = 0
    start = time.perf_counter_ns()
    workers[active[0]].stdin.write('G\n')
    if len(active) == 2 and not serial:
        time.sleep(0.003)
        delay = time.perf_counter_ns() - start
        workers[active[1]].stdin.write('G\n')
    # Workers cannot send samples until V. Read whichever DONE arrives first
    # so the other worker's completion does not inflate the GL host bracket.
    while pending:
        ready, _, _ = select.select(list(pending), [], [], 15)
        if not ready:
            raise RuntimeError(f'{arm}: device completion timeout')
        for pipe in ready:
            name = pending.pop(pipe)
            done = pipe.readline().split()
            received[name] = time.perf_counter_ns() - start
            if len(done) != 2 or done[0] != 'DONE' or int(done[1]) <= 0:
                raise RuntimeError(f'{name}: missing device completion')
            ns[name] = int(done[1])
            if serial and pending:
                workers[active[1]].stdin.write('G\n')

    for name in active:
        workers[name].stdin.write('V\n')
    series = []
    for name in active:
        proc = workers[name]
        if name != 'gl':
            series.append(samples(proc))
            if arm == 'streams':
                series.append(samples(proc))
        expect(proc, 'VERIFIED')
    # Retain CUDA-to-CUDA offsets, never a machine epoch or an inferred GL offset.
    origin = min((ts[0] for ts, _ in series), default=0)
    columns = ['', '', '', '']
    for i, (ts, sm) in enumerate(series):
        columns[2*i] = ' '.join(str(t - origin) for t in ts)
        columns[2*i + 1] = sm
    return (max(received.values()), ns['gl'], ns['cuda'], ns['peer'], delay,
            *columns, received['cuda'], received['gl'])


def study(uuid):
    rng = random.Random(42)
    with gzip.open('samples.csv.gz', 'xt', compresslevel=3, newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('restart batch arm seed host_ns gl_ns cuda_ns peer_ns delay_ns '
                     't0 sm0 t1 sm1 c_done_ns g_done_ns'.split())
        seed = 0
        for restart in range(5):
            with launch('gl', uuid) as gl, launch('probe', uuid) as cuda, launch('probe', uuid) as peer:
                workers = dict(gl=gl, cuda=cuda, peer=peer)
                for batch in range(12):
                    for arm in rng.sample(ARMS, len(ARMS)):
                        seed += 8  # disjoint GL frame IDs and distinct CUDA seeds
                        out.writerow((restart, batch, arm, seed, *trial(workers, arm, seed)))
            f.flush()
            print(f'restart {restart} verified', flush=True)


if __name__ == '__main__':
    study(sys.argv[1])
