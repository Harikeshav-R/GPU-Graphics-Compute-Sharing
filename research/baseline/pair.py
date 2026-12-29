"""Drive two independently launched GPU workers. All host intervals use one clock."""
import contextlib
import random
import statistics
import subprocess
import sys
import time


@contextlib.contextmanager
def launch(name, uuid):
    with subprocess.Popen(['./' + name, uuid], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=1) as proc:
        expect(proc, 'READY')
        yield proc
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f'{name} failed during shutdown')


def expect(proc, message):
    line = proc.stdout.readline().strip()
    if line != message:
        raise RuntimeError(f'expected {message} from {proc.args[0]}, got {line!r}')


def batch(active, rounds, short, index, serial):
    for name, proc in active:
        print(index * 8, rounds[name], int(short), file=proc.stdin)
    for _, proc in active:
        expect(proc, 'ARMED')

    # Both workers have acknowledged the frame IDs. In serial mode the second
    # release is withheld until the first device completion (never readback).
    device = {'gl': 0, 'compute': 0}
    start = time.perf_counter_ns()
    if not serial:
        for _, proc in active:
            proc.stdin.write('G\n')
    for name, proc in active:
        if serial:
            proc.stdin.write('G\n')
        result = proc.stdout.readline().split()
        if len(result) != 2 or result[0] != 'DONE' or int(result[1]) <= 0:
            raise RuntimeError(f'{name}: missing device completion')
        device[name] = int(result[1])
    elapsed = time.perf_counter_ns() - start

    for _, proc in active:
        proc.stdin.write('V\n')
    for _, proc in active:
        expect(proc, 'VERIFIED')
    return elapsed, device['gl'], device['compute']


def calibrate(name, proc):
    # Three solo passes, discarding one warmup per pass. The last pass only
    # measures the final choice. Bound rounds even for anomalous timings.
    rounds = 1024
    column = 1 if name == 'gl' else 2
    for step in range(3):
        times = [batch([(name, proc)], {name: rounds}, False, i, False)[column]
                 for i in range(4)]
        median = statistics.median(times[1:])
        print('pilot', name, rounds, median, file=sys.stderr, flush=True)
        if step < 2:
            rounds = max(16, min(262144, round(rounds * 16_000_000 / median)))
    return rounds


def run(uuid, rounds, short, rep, arms):
    with launch('gl', uuid) as gl, launch('compute', uuid) as compute:
        g, c = ('gl', gl), ('compute', compute)
        for arm in arms:
            active = {'gl': [g], 'compute': [c], 'gc': [g, c], 'cg': [c, g], 'async': [g, c]}[arm]
            for index in range(12):
                # Balance the tiny pipe-release skew without waiting between sends.
                if arm == 'async' and index:
                    active.reverse()
                times = batch(active, rounds, short, index, arm in ('gc', 'cg'))
                print(rep, 'short' if short else 'long', arm, index, active[0][0], *times,
                      sep=',', flush=True)


if __name__ == '__main__':
    mode, uuid, *args = sys.argv[1:]
    if mode == 'pilot':
        with launch('gl', uuid) as gl, launch('compute', uuid) as compute:
            print(calibrate('gl', gl), calibrate('compute', compute))
    elif mode == 'study':
        rng = random.Random(42)
        for restart in range(5):
            for short in (False, True):
                arms = ['gl', 'compute', 'gc', 'cg', 'async']
                rng.shuffle(arms)
                run(uuid, dict(gl=1 if short else int(args[0]), compute=int(args[1])), short, restart, arms)
    elif mode == 'trace':
        gl_rounds, compute_rounds, arm = args
        run(uuid, dict(gl=int(gl_rounds), compute=int(compute_rounds)), False, 0, [arm])
    else:
        raise ValueError('expected pilot, study or trace')
