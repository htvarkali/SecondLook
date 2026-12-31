"""Exact clocks for the registered change in ranking time. See SHIFT9.md."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import choice9 as m
import transfer9 as t
import study8 as s


LOCK = s.HERE/'shift-lock9.json'
SEEDS = range(92200, 92224)
ARMS = ('Price', 'Tuned', 'Delay', 'Shift', 'LatePrice')


def plan():
    forecast = json.loads(t.LOCK.read_bytes())
    t.check(forecast)
    cells = {}
    for name in m.TASKS:
        prior = forecast[name]
        cells[name] = {}
        for cell, (_, stride) in s.CELLS.items():
            lock = prior['cells'][cell]['lock']
            first = ((lock['start']-1)//stride+1)*stride
            configs = {}
            for a in ARMS:
                role = (lock['delay'] if a in ('Delay', 'Shift') else
                        'Tuned' if a == 'Tuned' else 'Price')
                block, window, rank = lock['policies'][role]
                if a in ('Shift', 'LatePrice') and 0 < rank < first:
                    rank = first
                start = 1 if a in ('Price', 'Tuned') else lock['start']
                configs[a] = [[block, window, rank], start, role == 'Dual']
            cells[name][cell] = configs
    files = {f: sha256((s.HERE/f).read_bytes()).hexdigest()
             for f in (*t.FILES, 'forecast9.json', 'SHIFT9.md', 'shift9.py')}
    return dict(seeds=list(SEEDS), cells=cells, files=files)


def validate(raw, frozen):
    assert frozen == plan()
    assert raw['lock'] == sha256(LOCK.read_bytes()).hexdigest()
    forecasts = json.loads(t.LOCK.read_bytes())
    for task in m.TASKS:
        n = {'usps': 2007, 'gas': 3600}[task]
        goal = (forecasts[task]['pct']*n+99)//100
        assert raw[task]['goal'] == goal
        rows = raw[task]['rows']
        assert sorted((r['seed'], r['cell']) for r in rows) == sorted(
            (seed, cell) for seed in SEEDS for cell in s.CELLS)
        for row in rows:
            stride = s.CELLS[row['cell']][1]
            counts = np.array(row['audit'])
            assert len(counts) == s.STEPS//stride and np.all((counts >= 0) & (counts <= n))
            assert set(row['runs']) == set(ARMS)
            for a, rec in row['runs'].items():
                cfg, start, _ = frozen['cells'][task][row['cell']][a]
                skip = (start-1)//stride
                j, correct = s.crossing(counts[skip:], goal)
                hit = (j+skip)*stride if j else 0
                s.verify(rec, (hit, correct))
                assert rec['checks'] == (hit or s.STEPS)//stride-skip
                assert 0 <= rec['sort_ns'] < rec['ns']
                assert rec['checks'] <= rec['seen'] <= rec['checks']*n
                if not (start <= cfg[2] < (hit or s.STEPS)):
                    assert rec['sort_ns'] == 0


def run(engine, panel, task, frozen):
    n = len(panel[3])
    pct = json.loads(t.LOCK.read_bytes())[task]['pct']
    goal = (n*pct+99)//100
    engine.trial(s.prepare(panel, 92999, 8), n+1, (128, 8, 0))
    rows = []
    for seed in SEEDS:
        for cell in s.scheduled(list(s.CELLS), seed):
            ordered, stride = s.CELLS[cell]
            data = s.prepare(panel, seed, s.STEPS, ordered)
            records = {}
            for a in s.scheduled(ARMS, seed + stride*10000 + int(ordered)*1000):
                cfg, start, full = frozen['cells'][task][cell][a]
                records[a] = engine.trial(data, goal, cfg, stride, start, full=full)[0]
            rows.append(dict(seed=seed, cell=cell, runs=records))
    for row in rows:
        ordered, stride = s.CELLS[row['cell']]
        data = s.prepare(panel, row['seed'], s.STEPS, ordered)
        _, scores, _ = engine.trial(data, n+1, (0, 0, 0), stride)
        row['audit'] = scores[stride-1::stride].tolist()
    return dict(goal=goal, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['lock', 'collect'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    if not __debug__ or args.out.exists():
        raise RuntimeError('require assertions and new output')
    raw = plan()
    if args.mode == 'collect':
        assert args.data and raw == json.loads(LOCK.read_bytes())
        frozen = raw
        raw = dict(lock=sha256(LOCK.read_bytes()).hexdigest(), meta=s.metadata())
        with tempfile.TemporaryDirectory() as temp:
            engine = t.floor8.build(temp)
            for task in m.TASKS:
                raw[task] = run(engine, t.data9.load(args.data, task, 'test'), task, frozen)
        validate(raw, frozen)
    with args.out.open('x') as f:
        json.dump(raw, f, separators=(',', ':'))
        f.write('\n')


if __name__ == '__main__':
    main()
