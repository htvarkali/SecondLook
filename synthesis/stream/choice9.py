"""Choose a cache policy from two endpoint bills. No elapsed times enter."""
from fractions import Fraction
import numpy as np
import study8 as s
from floor8 import ON_DEMAND

TASKS = ('usps', 'gas')
DEV = range(91100, 91105)
TEST = range(91200, 91224)
CONTROLS = ('Full', 'Cut', 'Eager', 'Dual', 'Immediate', 'Demand', 'DemandRank')
ARMS = (*CONTROLS, 'Tuned', 'Price', 'Delay')
PRICES = (16, 64)


def options(stride):
    configs = s.grid(stride)
    configs['Tuned'] = configs.pop('Window')
    configs['Demand'] = [(b, ON_DEMAND, 0) for b in (128, 512)]
    configs['DemandRank'] = [(b, ON_DEMAND, 16) for b in (128, 512)]
    return {name: configs[name] for name in (*CONTROLS, 'Tuned')}


def bills(events, d, c):
    """Work in multiplication equivalents. See TRANSFER9.md for the assumptions."""
    h = 128
    steps = events['hit'] or s.STEPS
    base = (events['dense']*d*h + events['pairs']*d + events['propagated']*h
            + events['seen']*h*(c+16) + steps*8*h*(2*d+3*c)
            + events['sorted_rows']*8*(d+h) + events['tiles']*4096)
    return [base + price*d*events['purchases'] for price in PRICES]


def choose(cost):
    """Minimize maximum relative cost over a continuum of nonnegative prices."""
    candidates = cost['Tuned']
    oracle = [min(pair[j] for pair in candidates) for j in range(2)]
    best = [min(pair[j] for a in CONTROLS for pair in cost[a]) for j in range(2)]
    ratios = [max(Fraction(pair[j], oracle[j]) for j in range(2)) for pair in candidates]
    index = min(range(len(candidates)), key=ratios.__getitem__)
    chosen = candidates[index]
    worst = max(Fraction(chosen[j], best[j]) for j in range(2))
    return dict(index=index, within=float(ratios[index]), saving=float(1-worst),
                forecast=bool(20*worst <= 19))


def select(rows, stride):
    grid = options(stride)
    times, costs, policies = {}, {}, {}
    for arm, configs in grid.items():
        times[arm] = [sum(r['ns'][arm][i] for r in rows) for i in range(len(configs))]
        costs[arm] = [[sum(r['cost'][arm][i][j] for r in rows) for j in range(2)]
                      for i in range(len(configs))]
        i = min(range(len(configs)), key=times[arm].__getitem__)
        policies[arm] = list(configs[i])
    model = choose(costs)
    policies['Price'] = list(grid['Tuned'][model['index']])
    fastest = min(grid, key=lambda arm: min(times[arm]))
    middle = sorted(r['hit'] or s.STEPS for r in rows)[len(rows)//2]
    return dict(policies=policies, model=model, delay=fastest, start=max(1, middle//2))


def verify(raw, frozen):
    for task in TASKS:
        spec = frozen[task]
        p = raw[task]
        n = p['n']
        assert n == {'gas': 3600, 'usps': 2007}[task]
        assert p['goal'] == (n*spec['pct']+99)//100
        assert sorted((r['seed'], r['cell']) for r in p['rows']) == sorted(
            (seed, cell) for seed in TEST for cell in s.CELLS)
        for row in p['rows']:
            cell = row['cell']
            policy = spec['cells'][cell]['lock']
            stride = s.CELLS[cell][1]
            audit = np.array(row['audit'])
            assert audit.shape == (s.STEPS//stride,) and np.all((audit >= 0) & (audit <= n))
            assert set(row['runs']) == set(ARMS)
            for arm, result in row['runs'].items():
                start = policy['start'] if arm == 'Delay' else 1
                first = (start-1)//stride
                step, correct = s.crossing(audit[first:], p['goal'])
                hit = (first+step)*stride if step else 0
                s.verify(result, (hit, correct))
                checks = (hit or s.STEPS)//stride - first
                assert 0 <= result['sort_ns'] < result['ns']
                assert result['checks'] == checks and checks <= result['seen'] <= checks*n
                if arm in ('Full', 'Dual', 'Eager'):
                    assert result['seen'] == n*checks
                if arm in ('Demand', 'DemandRank'):
                    assert result['pairs'] == result['propagated']
