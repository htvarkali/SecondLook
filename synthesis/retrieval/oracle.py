"""Retrospective certificate lower bound. No new timing observations or tuning."""
from collections import defaultdict
import heapq
import json
import tempfile
from pathlib import Path

import numpy as np

import online_rank
import personalize as p
from analysis_online import read


def minimum(intervals, demand):
    """Minimum number of inclusive unit-cost intervals covering integral demand."""
    remaining = sorted(intervals, reverse=True)
    available, used = [], []
    paid = 0
    for j, need in enumerate(demand):
        while remaining and remaining[-1][0] <= j:
            _, end = remaining.pop()
            heapq.heappush(available, -end)
        while used and used[0] < j:
            heapq.heappop(used)
        while len(used) < need:
            if not available or -available[0] < j:
                raise ValueError('Insufficient certificates')
            heapq.heappush(used, -heapq.heappop(available))
            paid += 1
    return paid


def truth(data, events, seed):
    """Infer one updated bit from the aggregate count difference after each event."""
    engine = online_rank.Engine(p.catalog(data, seed), seed, data['targets'],
                                p.ordering(data), p.FIXED, 'Dirty')
    status = (data['targets'] < 10).astype(np.int32)
    last = int(status.sum())
    bits = []
    for j, u in enumerate(events[:, 0]):
        engine.advance(events[j:j+1])
        result = engine.check(1)
        assert result['rows'] == 1
        status[u] += result['hits'] - last
        last = result['hits']
        assert status[u] in (0, 1)
        bits.append(int(status[u]))
    return bits


def oracle(initial, users, bits, cad, target):
    n = len(initial)
    values = list(map(int, initial))
    hits = sum(values)
    free = [n-hits, hits]
    start = [-1]*n
    demand = [[], []]
    intervals = [[], []]
    passed = 0
    touched = 0
    for t, offset in enumerate(range(0, len(users), cad)):
        changed = {}
        for u, bit in zip(users[offset:offset+cad], bits[offset:offset+cad]):
            changed[int(u)] = bit
        for u, bit in changed.items():
            old = values[u]
            if start[u] < 0:
                free[old] -= 1
            else:
                intervals[old].append((start[u], t-1))
            start[u], values[u] = t, bit
            hits += bit-old
        touched += len(changed)
        demand[0].append(max(0, n-target+1-free[0]) if hits < target else 0)
        demand[1].append(max(0, target-free[1]) if hits >= target else 0)
        if hits >= target:
            passed = t+1
            break
    for i, a in enumerate(start):
        if a >= 0:
            intervals[values[i]].append((a, len(demand[0])-1))
    best = [minimum(xs, ys) for xs, ys in zip(intervals, demand)]
    return dict(misses=best[0], hits=best[1], optimal=sum(best), dirty=touched, stop=passed)


def explain(initial, users, bits, cad, target, bound):
    """Reconstruct FIFO using only the bits revealed on its own refreshes."""
    from collections import deque

    value = list(map(int, initial))
    queue, dirty = deque(), set()
    known = sum(value)
    pos = neg = pass_neg = 0
    for j, offset in enumerate(range(0, len(users), cad)):
        actual = 0
        for u, bit in zip(users[offset:offset+cad], bits[offset:offset+cad]):
            if u not in dirty:
                queue.append(u)
                dirty.add(u)
                known -= value[u]
            value[u] = bit
        while known < target <= known+len(queue):
            u = queue.popleft()
            dirty.remove(u)
            known += value[u]
            pos += value[u]
            actual += 1-value[u]
        if known >= target:
            assert bound['stop'] == j+1
            pass_neg = actual
            break
        neg += actual
    else:
        assert not bound['stop']
    assert neg >= bound['misses'] and pos >= bound['hits']
    return dict(extra_misses=neg-bound['misses'], extra_hits=pos-bound['hits'],
                misses_on_pass=pass_neg)


def audit(archive):
    pilot, records = read()
    data = p.load(archive, False)
    assert data['meta'] == pilot['meta'] and p.config() == pilot['env']
    report = []
    for r in records:
        seed = r['seed']
        events = p.observations(data, seed)
        labels = truth(data, events, seed)
        for trial in r['trials']:
            cad = trial['cadence']
            evidence = oracle(data['targets'] < 10, events[:, 0], labels, cad, trial['target'])
            runs = trial['runs']
            assert evidence['stop'] == runs['Census']['hit']
            assert evidence['dirty'] == runs['Dirty']['rows']
            for name in p.METHODS:
                if not name.startswith('Late'):
                    assert evidence['optimal'] <= runs[name]['rows']
            gap = explain(data['targets'] < 10, events[:, 0], labels, cad, trial['target'], evidence)
            assert sum(gap.values())+evidence['optimal'] == runs['Wait']['rows']
            report.append(dict(**gap, seed=seed, cadence=cad, wait=runs['Wait']['rows'], **evidence))
    return report


def report(records):
    totals = defaultdict(lambda: defaultdict(int))
    for e in records:
        for key in ('dirty','wait','misses','hits','optimal','extra_misses','extra_hits','misses_on_pass'):
            totals[e['cadence']][key] += e[key]
    for cad in p.CADENCES:
        s = totals[cad]
        print(cad, dict(s), round(100*(1-s['optimal']/s['wait']), 4))


if __name__ == '__main__':
    import sys
    if not __debug__:
        raise SystemExit('Assertions required')
    if len(sys.argv) == 1:
        report(json.loads((p.ROOT/'bounds.json').read_text()))
    elif len(sys.argv) == 3:
        with tempfile.TemporaryDirectory() as folder:
            online_rank.build(Path(folder)/'online.dylib')
            result = audit(Path(sys.argv[1]))
            p.save(Path(sys.argv[2]), result)
            report(result)
    else:
        raise SystemExit('Pass original zip path and a fresh JSON path or neither.')
