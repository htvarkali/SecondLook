"""Exact price-independent worst-case ceilings. No observed gains are inputs."""
import json
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def bounds(k, m, fixed_cap=None):
    if not (k >= 1 and m >= 1):
        raise ValueError('Need two nonempty groups')
    # Integer recurrence for Z_d and its first moment. Avoid a scan over grids.
    weight = mass = 1
    total = 0
    best = Q(0)
    peak = 0
    for a in range(1, min(k, m)+1):
        weight = weight*(k-a+1)*(m-a+1)//(a*a)
        mass += weight
        total += a*weight
        if fixed_cap is None or a == fixed_cap:
            # 1 - mu_d / min(d, KM/(K+M)), as an exact rational.
            if a*(k+m) <= k*m:
                x, y = total, a*mass
            else:
                x, y = total*(k+m), mass*k*m
            if (y-x)*best.denominator > best.numerator*y:
                best, peak = Q(y-x, y), a
    d = min(k, m) if fixed_cap is None else fixed_cap
    if not 0 <= d <= min(k, m):
        raise ValueError('Impossible cap')
    return dict(k=k, m=m, batch_percent=100*float(best), maximizing_cap=peak if fixed_cap is None else d,
                individual_upper_percent=100*float(min(Q(d, k*(k-d+1)), Q(1, k+1))))


def ceilings():
    def load(name):
        return json.loads((ROOT/name).read_bytes())
    text = load('scale/development/freeze.json')['tasks']
    dense = load('dense/development/freeze.json')['plan']
    p = load('retrieval/pilot.json')
    n = p['meta']['evaluation']
    a, b = p['threshold']
    panels = [(name, 12288, t['target']) for name, t in text.items()]
    panels += [('dense', 12288, dense['target']), ('retrieval', n, (a*n+b-1)//b)]
    result = {name: bounds(size-target+1, target-1) for name, size, target in panels}
    result['dense_design_128'] = bounds(12288-dense['target']+1, dense['target']-1, 128)
    return result


if __name__ == '__main__':
    print(json.dumps(ceilings(), indent=2))
