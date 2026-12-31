"""Retrospective counterfactual using the independent NumPy forward and update path."""
import argparse
import json
from pathlib import Path
import numpy as np

import assess9 as assess
import choice9 as model
import data9
from demand8 import demand, trajectory
import study8 as s


def replay(folder):
    forecast = json.loads(assess.t.LOCK.read_bytes())
    raw = json.loads((s.HERE/'transfer9.json').read_bytes())
    list(assess.analyze(raw, forecast))
    out = {}
    for name in model.TASKS:
        panel = data9.load(folder, name, 'test')
        goal = raw[name]['goal']
        cells = forecast[name]['cells']
        rows = {(r['seed'], r['cell']): r for r in raw[name]['rows']}
        out[name] = []
        for seed in model.TEST:
            for ordered in (False, True):
                configs = [(k, st) for k, (o, st) in s.CELLS.items() if o == ordered]
                first = {k: ((cells[k]['lock']['start']-1)//st+1)*st for k, st in configs}
                inputs = s.prepare(panel, seed, s.STEPS, ordered)
                errors, orders = trajectory(inputs, {16, *first.values()})
                counts = len(panel[3])-errors.sum(axis=1)
                for cell, stride in configs:
                    row = rows[seed, cell]
                    assert counts[stride-1::stride].tolist() == row['audit']
                    lock = cells[cell]['lock']
                    role = lock['delay']
                    spec = dict(lock, delay_arm=role)
                    for arm in model.ARMS:
                        seen = demand(errors, orders, goal, stride, spec, arm)
                        rec = row['runs'][arm]
                        assert (len(seen)*stride == (rec['hit'] or s.STEPS)
                                and sum(seen) == rec['seen']
                                and np.count_nonzero(seen) == rec['checks'])
                    block, width, rank = lock['policies'][role]
                    if rank and rank < first[cell]:
                        spec['policies'] = {role: [block, width, first[cell]]}
                    revised = demand(errors, orders, goal, stride, spec, 'Delay')
                    original = row['runs']['Delay']
                    assert len(revised)*stride == (original['hit'] or s.STEPS)
                    out[name].append(dict(seed=seed, cell=cell, shifted=sum(revised)))
            print('audited', name, seed, flush=True)
    return out


def report(out):
    raw = json.loads((s.HERE/'transfer9.json').read_bytes())
    forecast = json.loads(assess.t.LOCK.read_bytes())
    list(assess.analyze(raw, forecast))
    lines = ['# The ranking missed by a late start', '',
             'Retrospective diagnostic. A separate NumPy implementation reconstructed the complete '
             'correct counts and row totals for all ten measured arms. Shifted moves an already scheduled '
             'sort that precedes the first eligible check to that first check. Other choices are unchanged. '
             'The table counts inspection visits, including repeat visits to a row at different updates. '
             'It gives no clock for the hypothetical policy.', '',
             '| Data | Cell | First eligible | Price | Delay | Shifted | Reduction vs Delay |',
             '|---|---|---:|---:|---:|---:|---:|']
    for task in model.TASKS:
        for cell, (_, stride) in s.CELLS.items():
            start = forecast[task]['cells'][cell]['lock']['start']
            records = [r['runs'] for r in raw[task]['rows'] if r['cell'] == cell]
            changed = [v for v in out[task] if v['cell'] == cell]
            assert sorted(v['seed'] for v in changed) == list(model.TEST)
            assert all(isinstance(r['shifted'], int) and r['shifted'] > 0 for r in changed)
            shifted = sum(v['shifted'] for v in changed)
            price, delay = [sum(r[a]['seen'] for r in records) for a in ('Price', 'Delay')]
            first = ((start-1)//stride+1)*stride
            lines.append(f'| {task} | {cell} | {first} | {price:,} | {delay:,} | {shifted:,} | '
                         f'{1-shifted/delay:.2%} |')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.data:
        if not args.out or args.out.exists():
            parser.error('need a new --out file for reconstruction')
        result = replay(args.data)
        with args.out.open('x') as f:
            json.dump(result, f, sort_keys=True, separators=(',', ':'))
            f.write('\n')
    else:
        print(report(json.loads((s.HERE/'replay9.json').read_bytes())), end='')
