"""Prospective MovieLens full-catalog hit@10 benchmark. See PROTOCOL.md."""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

import data_rank
import rank

HERE = Path(__file__).resolve().parent
STEPS = 16
RATES = (.02, .06, .12)
PILOT = list(range(62100, 62108))
EVAL = list(range(63100, 63128))
PROBES = [32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072]
RAW = ['Full', 'RawRow', 'RawDouble']
BASE = RAW + ['Row', 'Double', 'Single', 'Inner', 'Nested', 'Priority']
ARMS = BASE + ['Flex', 'Late', 'Subset', 'FlexLate', 'FlexSubset']
REPS = 2


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    return dict(sources={s: digest(HERE / s) for s in (
        'data_rank.py', 'train_rank.hpp', 'rank.cpp', 'rank.py', 'study.py', 'PROTOCOL.md')},
        platform=platform.system(), release=platform.release(), machine=platform.machine(),
        python=platform.python_version(), numpy=np.__version__,
        threads={k: os.environ[k] for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')})


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, separators=(',', ':'), allow_nan=False)
        f.write('\n')


def training(data, seed):
    n = len(data['pairs']) // 2
    return data_rank.triples(data, seed, n * STEPS).reshape(STEPS, n, 3)


def partition(live, target, grid, nested, single=False):
    """Exact DAG shortest path for our *proxy*, not a time oracle."""
    live = np.asarray(live)
    if live.ndim != 2 or live.shape[1] != len(grid):
        raise ValueError('trace / grid mismatch')
    best = [(0., [])]
    for j in range(1, len(grid)):
        options = []
        for i in range(j):
            if single and i and j < len(grid) - 1:
                continue
            rows = live[:, i]
            price = rows * (grid[j] - grid[i] + 64) + 32768
            if nested:
                price = np.where(rows < target, 0, price)
            options.append((best[i][0] + float(price.mean()), best[i][1] + [grid[j]]))
        best.append(min(options))
    return best[-1][1]


def layouts(traces, target, grid):
    end = grid[-1]
    paths = dict(Full=('matrix', [end]), Row=('row', [end]),
                 Double=('nested', [64, 128, 256, 512, 1024, 2048, end]))
    for name in ['Single', 'Inner', 'Nested', 'Priority']:
        path = partition(traces, target, grid, name != 'Inner', name == 'Single')
        if name == 'Priority' and len(path) == 1:
            path = [128, end]
        mode = dict(Inner='matrix', Priority='priority').get(name, 'nested')
        paths[name] = (mode, path)
    paths.update(RawRow=paths['Row'], RawDouble=paths['Double'])
    return paths


def first_costs(train, scores, passed, masks):
    """One cost per nonempty checkpoint mask on all pilot paths."""
    visits = (masks[:, None] >> np.arange(train.shape[1])) & 1
    total = np.zeros(len(masks))
    hits = np.zeros(len(masks), dtype=np.int32)
    for t, s, p in zip(train, scores, passed):
        success = visits * p
        alive = (np.cumsum(success, axis=1) - success == 0)
        hits += success.any(axis=1)
        total += ((t + visits * s) * alive).sum(axis=1)
    return total, hits


def choose(bench, paths, scale):
    """Pick pilot arms separately for full, suffix and arbitrary mask objectives."""
    n = STEPS
    costs = np.asarray([b['scores'] for b in bench]).mean(axis=-1) * scale
    overhead = np.asarray([b['setup'] for b in bench]).mean(axis=0) * len(bench)
    train = np.array([b['train'] for b in bench])
    passed = np.array([b['pass'] for b in bench], dtype=int)
    masks = np.arange(1, 1 << n)
    suffix = ((masks | (masks - 1)) == (1 << n) - 1)
    pilots = {}
    variants = {}
    for i, name in enumerate(BASE):
        variants[name] = [name] * n
        pilots[name] = (costs[:, :, i], overhead[int(name not in RAW)])
    # The composite always packs popular order. All choices share that layout.
    mean = costs[:, :, len(RAW):].mean(axis=0)
    decisions = np.argmin(mean, axis=1) + len(RAW)
    variants['Mixed'] = [BASE[int(i)] for i in decisions]
    pilots['Mixed'] = (costs[:, np.arange(n), decisions], overhead[1])
    optimized = {}
    for name, (price, setup) in pilots.items():
        total, hits = first_costs(train, price, passed, masks)
        if not hits.max():
            raise ValueError('No pilot success')
        ratio = (total + setup) / np.maximum(hits, 1)
        # Preserve all attainable pilot successes, even for the looser endpoint.
        ratio[hits != hits.max()] = np.inf
        optimized[name] = {}
        for label, allowed in [('all', masks == masks[-1]), ('suffix', suffix), ('any', masks > 0)]:
            idx = np.where(allowed, ratio, np.inf).argmin()
            optimized[name][label] = [float(ratio[idx]), int(masks[idx])]
    plans = {}

    def set_plan(label, names, family):
        winner = min(names, key=lambda name: optimized[name][family])
        mask = optimized[winner][family][1]
        plans[label] = dict(popular=winner not in RAW, policy=winner, mask=mask,
                            actions=[paths[x] if mask >> j & 1 else None
                                     for j, x in enumerate(variants[winner])])
    for name in BASE:
        set_plan(name, [name], 'all')
    for label, family in [('Flex', 'all'), ('FlexLate', 'suffix'), ('FlexSubset', 'any')]:
        set_plan(label, ['Mixed', 'Nested', 'Priority'], family)
    for label, family in [('Late', 'suffix'), ('Subset', 'any')]:
        set_plan(label, BASE[:-2], family)
    return dict(estimated=optimized, mixed=variants['Mixed'], plans=plans)



def trace(data, stream, seed, rate, grid):
    model = rank.Model(data, seed, rate, True)
    n = len(data['queries'])
    live = []
    for batch in stream:
        model.train(batch)
        result = model.score(grid[1:], 1, 'matrix')
        assert len(result['live']) == len(grid)-1
        live.append([n] + result['live'])
    return live


def benchmark(data, seed, rate, paths, target, trace_rows):
    stream = training(data, seed)
    times = []
    models = {}
    for popular in [False, True]:
        start = clock()
        models[popular] = rank.Model(data, seed, rate, popular)
        times.append(clock() - start)
    scores, train, passed = [], [], []
    rng = np.random.default_rng(seed+3000)
    for t, batch in enumerate(stream):
        start = clock()
        models[False].train(batch)
        train.append(clock()-start)
        models[True].train(batch)
        criterion = trace_rows[t][-1] >= target
        passed.append(criterion)
        elapsed = np.empty((len(BASE), REPS), dtype=np.int64)
        for r in range(REPS):
            for i in rng.permutation(len(BASE)):
                name = BASE[i]
                model = models[name not in RAW]
                mode, depths = paths[name]
                start = clock()
                result = model.score(depths, target, mode)
                elapsed[i, r] = clock()-start
                assert result['passed'] == criterion
                assert result['pass_count'] in (-1, trace_rows[t][-1])
        scores.append(elapsed.tolist())
    return {'train': train, 'scores': scores, 'pass': passed, 'setup': times}


def develop(data, out):
    start = clock()
    grid = [0, *PROBES, data['n_items']]
    rate_screen = []
    for rate in RATES:
        series = []
        for seed in (61101, 61102):
            rows = trace(data, training(data, seed), seed, rate, grid)
            series.append([x[-1] for x in rows])
        rate_screen.append(series)
        print('Development', rate, series, flush=True)
    rate = RATES[int(np.argmax(np.mean(np.asarray(rate_screen)[:, :, -4:], axis=(1, 2))))]
    tuned = clock()
    traces = [trace(data, training(data, s), s, rate, grid) for s in PILOT]
    n = len(data['queries'])
    # Fix an attainable but nontrivial operational target on early training.
    med = np.median(np.asarray(traces)[:, :, -1], axis=0)
    count = max(1, math.floor(.85 * max(med)))
    paths = layouts(np.concatenate(traces), count, grid)
    print('Development threshold', count, n, 'paths', paths, flush=True)
    bench = [benchmark(data, s, rate, paths, count, rows) for s, rows in zip(PILOT, traces)]
    scale = data['meta']['evaluation'] / n
    decisions = choose(bench, paths, scale)
    end = clock()
    save(out, dict(environment=environment(), meta=data['meta'], rates=rate_screen, rate=rate,
                   threshold=[count, n], grid=grid, traces=traces, paths=paths, bench=bench,
                   common_tuning_ns=tuned-start, policy_ns=end-tuned, **decisions))


def validation_target(pilot, n):
    a, b = pilot['threshold']
    return (a*n+b-1)//b


def attempt(data, stream, seed, rate, plan, target):
    checks = []
    updates = []
    hit = None
    start = clock()
    model = rank.Model(data, seed, rate, plan['popular'])
    setup = clock()-start
    for t, (batch, action) in enumerate(zip(stream, plan['actions'])):
        begin = clock()
        model.train(batch)
        updates.append(clock()-begin)
        if action is not None:
            mode, depths = action
            begin = clock()
            result = model.score(depths, target, mode)
            elapsed = clock()-begin
            checks.append(dict(t=t+1, ns=elapsed, **result))
            if result['passed']:
                hit = t+1
                break
    total = clock()-start
    return dict(setup=setup, train=updates, checks=checks, hit=hit, total=total)


def orders():
    rng = np.random.default_rng(647204)
    k = len(ARMS)
    assert len(EVAL) == 2*k and k % 2 == 0
    # Williams design. Each ordered adjacent pair occurs once per square.
    base = np.array([(-1)**(i+1)*((i+1)//2) for i in range(k)])
    order = []
    for _ in range(2):
        perm = rng.permutation(ARMS)
        order.extend(perm[(base+offset) % k].tolist() for offset in rng.permutation(k))
    return order


def evaluate(data, pilot_path, out):
    pilot = json.loads(pilot_path.read_bytes())
    assert pilot['environment'] == environment() and pilot['meta'] == data['meta']
    n = len(data['queries'])
    target = validation_target(pilot, n)
    rate = pilot['rate']
    # A disjoint unrecorded warm-up of the code paths, without measuring a seed.
    model = rank.Model(data, 63000, rate, True)
    for mode, depths in pilot['paths'].values():
        model.score(depths, target, mode)
    del model
    with out.open('x') as f:
        for seed, order in zip(EVAL, orders()):
            start = clock()
            stream = training(data, seed)
            stream_ns = clock()-start
            runs = {arm: attempt(data, stream, seed, rate, pilot['plans'][arm], target)
                    for arm in order}
            # Independent full trajectory, beyond the first crossing, off clock.
            rows = trace(data, stream, seed, rate, pilot['grid'])
            record = dict(seed=seed, target=target, stream_ns=stream_ns, order=order,
                          pilot_sha256=digest(pilot_path), runs=runs, audit=rows)
            f.write(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
            print('Completed block', seed, flush=True)
            verify(record, pilot)


def verify(rec, pilot):
    n = pilot['meta']['evaluation']
    target = validation_target(pilot, n)
    assert target == rec['target'] and len(rec['audit']) == STEPS
    order = orders()[EVAL.index(rec['seed'])]
    assert rec['order'] == order == list(rec['runs'])
    for row in rec['audit']:
        assert row[0] == n and len(row) == len(pilot['grid'])
        assert sorted(row, reverse=True) == row and row[-1] >= 0
    for name, run in rec['runs'].items():
        actions = pilot['plans'][name]['actions']
        wanted = []
        hit = None
        for i, action in enumerate(actions):
            if action:
                wanted.append(i+1)
                if rec['audit'][i][-1] >= target:
                    hit = i+1
                    break
        assert run['hit'] == hit and len(run['train']) == (hit or STEPS)
        assert wanted == [c['t'] for c in run['checks']]
        assert 0 < run['setup'] + sum(run['train']) + sum(c['ns'] for c in run['checks']) <= run['total']
        for c in run['checks']:
            i = c['t']-1
            truth = rec['audit'][i][-1]
            assert c['passed'] == (truth >= target)
            assert c['pass_count'] in (-1, truth)
            assert 0 < c['pairs'] <= n * pilot['grid'][-1]
            if actions[i][0] == 'matrix':
                assert c['pass_count'] == truth


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('phase', choices=('develop', 'evaluate'))
    arg.add_argument('archive', type=Path)
    arg.add_argument('out', type=Path)
    arg.add_argument('--pilot', type=Path)
    opts = arg.parse_args()
    if not __debug__ or opts.out.exists() or any(v != '1' for v in environment()['threads'].values()):
        sys.exit('Use assertions, a new output path and one thread (see PROTOCOL.md).')
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        rank.build(Path(temp)/'rank.dylib')
        data = data_rank.load(opts.archive, opts.phase == 'develop')
        if opts.phase == 'develop':
            develop(data, opts.out)
        else:
            if not opts.pilot:
                arg.error('Specify a pilot file')
            evaluate(data, opts.pilot, opts.out)


if __name__ == '__main__':
    main()
