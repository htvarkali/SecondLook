"""Development-only forecasts and paired timing on two new panels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import choice9 as model
import cost9
import data9
import floor8
import study8 as s

LOCK = s.HERE/'forecast9.json'
FILES = ('engine8.py', 'net.cpp', 'floor8.py', 'study8.py', 'pilot.json',
         'TRANSFER9.md', 'DATA9.md', 'data9.py', 'cost9.py', 'choice9.py', 'transfer9.py')


def pinned():
    return {name: sha256((s.HERE/name).read_bytes()).hexdigest() for name in FILES}


def pilot(engine, panel):
    n, d = panel[2].shape
    c = int(panel[1].max())+1
    curves = {}
    for seed in model.DEV:
        data = s.prepare(panel, seed, s.STEPS)
        rec, counts, _ = engine.trial(data, n+1, (0, 0, 0))
        curves[str(seed)] = dict(counts=counts.tolist(), ns=rec['ns'])
    pct = max(1, 96*sorted(max(r['counts']) for r in curves.values())[2]//n)
    goal = (pct*n+99)//100
    cells = {}
    for cell, (ordered, stride) in s.CELLS.items():
        rows = []
        grid = model.options(stride)
        jobs = [(a, i, cfg) for a in grid for i, cfg in enumerate(grid[a])]
        for seed in model.DEV:
            data = s.prepare(panel, seed, s.STEPS, ordered)
            tick = time.perf_counter_ns()
            rec, counts, scores = engine.trial(data, n+1, (0, 0, 0), trace=True)
            if not ordered:
                assert counts.tolist() == curves[str(seed)]['counts']
            hit, correct = s.crossing(counts[stride-1::stride], goal)
            expected = hit*stride, correct
            trace = cost9.Trace(scores, data[3])
            costs = {a: [] for a in grid}
            events = {}
            for a, i, cfg in jobs:
                e = cost9.price(trace, data[3], goal, stride, cfg, a == 'Dual', d)
                s.verify(e, expected)
                events[a, i] = e
                costs[a].append(model.bills(e, d, c))
            modeling = time.perf_counter_ns()-tick
            del scores, trace
            times = {a: [None]*len(grid[a]) for a in grid}
            for a, i, cfg in s.scheduled(jobs, seed+10000*stride+1000*int(ordered)):
                result, _, _ = engine.trial(data, goal, cfg, stride, full=a == 'Dual')
                s.verify(result, expected)
                for key in ('seen', 'dense', 'pairs', 'propagated'):
                    assert events[a, i][key] == result[key], (key, a, cfg)
                times[a][i] = result['ns']
            rows.append(dict(seed=seed, hit=expected[0], correct=correct, ns=times,
                             cost=costs, modeling_ns=modeling, trace_ns=rec['ns']))
        lock = model.select(rows, stride)
        cells[cell] = dict(rows=rows, lock=lock)
        print(cell, pct, lock['model'], lock['policies']['Price'], flush=True)
    return dict(pct=pct, n=n, curves=curves, cells=cells)


def check(frozen):
    assert pinned() == frozen['files']
    for name in model.TASKS:
        p = frozen[name]
        n = p['n']
        assert n == {'usps': 2007, 'gas': 764}[name]
        assert set(p['curves']) == set(map(str, model.DEV))
        assert p['pct'] == max(1, 96*sorted(max(r['counts']) for r in p['curves'].values())[2]//n)
        for cell, (_, stride) in s.CELLS.items():
            info = p['cells'][cell]
            assert [row['seed'] for row in info['rows']] == list(model.DEV)
            assert model.select(info['rows'], stride) == info['lock']


def run(engine, panel, policy):
    n = len(panel[3])
    goal = (n*policy['pct']+99)//100
    rows = []
    for seed in model.TEST:
        for cell in s.scheduled(list(s.CELLS), seed):
            ordered, stride = s.CELLS[cell]
            data = s.prepare(panel, seed, s.STEPS, ordered)
            lock = policy['cells'][cell]['lock']
            records = {}
            for a in s.scheduled(model.ARMS, seed+10000*stride+1000*int(ordered)):
                role = lock['delay'] if a == 'Delay' else a
                start = lock['start'] if a == 'Delay' else 1
                cfg = lock['policies'][role]
                records[a] = engine.trial(data, goal, cfg, stride, start, full=role == 'Dual')[0]
            rows.append(dict(seed=seed, cell=cell, runs=records))
        print('completed', seed, flush=True)
    for row in rows:
        ordered, stride = s.CELLS[row['cell']]
        data = s.prepare(panel, row['seed'], s.STEPS, ordered)
        _, counts, _ = engine.trial(data, n+1, (0, 0, 0), stride)
        row['audit'] = counts[stride-1::stride].tolist()
    return dict(n=n, goal=goal, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pilot', 'test'])
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        raise RuntimeError('require assertions and new output')
    dev = args.mode == 'pilot'
    raw = dict(meta=s.metadata(), files=pinned())
    if not dev:
        frozen = json.loads(LOCK.read_bytes())
        check(frozen)
        raw['lock'] = sha256(LOCK.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as temp:
        engine = floor8.build(temp)
        for name in model.TASKS:
            panel = data9.load(args.data, name, 'dev' if dev else 'test')
            engine.trial(s.prepare(panel, 91999, 8), len(panel[3])+1, (128, 8, 0))
            t = time.perf_counter_ns()
            raw[name] = pilot(engine, panel) if dev else run(engine, panel, frozen[name])
            raw[name]['wall_ns'] = time.perf_counter_ns()-t
    if dev:
        check(raw)
    else:
        model.verify(raw, frozen)
    with args.output.open('x') as f:
        json.dump(raw, f, separators=(',', ':'))
        f.write('\n')


if __name__ == '__main__':
    main()
