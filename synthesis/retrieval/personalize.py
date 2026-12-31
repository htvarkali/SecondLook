"""Chronological cold-user replay, frozen item factors. See ONLINE.md."""
import argparse
import json
import math
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
from zipfile import ZipFile

import numpy as np

import data_rank
import online_rank
import stream
from study import digest, environment, save

ROOT = Path(__file__).resolve().parent
CUTOFF = 972676004
UPDATES = 20
CADENCES = (8, 64, 512)
METHODS = ('Census','Rescan','Dirty','EagerWitness','Lazy','Stack','Witness','Recent',
           'Jump','Wait','Reserve','LateJump','LateWait','LateReserve')
PILOTS = list(range(68101, 68109))
SEEDS = list(range(69101, 69129))
FIXED = .06


def config():
    cfg = environment()
    for name in ('ONLINE.md','online.cpp','online_rank.py','stream.cpp','stream.py','personalize.py'):
        cfg['sources'][name] = digest(ROOT/name)
    return cfg


def split(raw, dev, cutoff=CUTOFF):
    """Return historical interactions and only the selected cohort's later events."""
    users, u = np.unique(raw[:, 0], return_inverse=True)
    items, i = np.unique(raw[:, 1], return_inverse=True)
    valid = raw[:, 2] >= 4
    train = valid & (raw[:, 3] <= cutoff)
    pairs = np.column_stack((u[train], i[train])).astype(np.int32)
    seen = np.zeros((len(users), len(items)), np.uint8)
    seen[pairs[:, 0], pairs[:, 1]] = 1
    assert int(seen.sum()) == len(pairs)
    cold = ~seen.any(axis=1)
    later = np.flatnonzero(valid & cold[u])
    later = later[np.lexsort((i[later], raw[later, 3], u[later]))]
    counts = np.bincount(u[later], minlength=len(users))
    eligible = np.flatnonzero(counts > UPDATES)
    cohort = np.random.default_rng(678410).permutation(eligible)
    cut = len(cohort)//3
    selected = cohort[:cut] if dev else cohort[cut:]
    offsets = np.cumsum(counts)-counts
    window = later[offsets[selected, None]+np.arange(UPDATES+1)]
    assert np.all(u[window] == selected[:, None]) and raw[window, 3].min() > cutoff
    assert np.all(np.diff(np.sort(i[window], axis=1), axis=1) != 0)
    targets = i[window[:, -1]].astype(np.int32)
    idx = window[:, :-1].ravel()
    order = np.lexsort((i[idx], u[idx], raw[idx, 3]))
    history = np.column_stack((np.repeat(np.arange(len(selected)), UPDATES), i[idx]))[order].astype(np.int32)
    meta = dict(cutoff=cutoff, training=len(pairs), movies=len(items), development=cut,
                evaluation=len(cohort)-cut, universe=len(users), archive=data_rank.SHA,
                history_sha=sha256(pairs.astype('<i4').tobytes()).hexdigest(),
                cohort_sha=sha256(cohort.astype('<i4').tobytes()).hexdigest())
    return dict(seen=seen, pairs=pairs, n_users=len(users), n_items=len(items),
                targets=targets, history=history, meta=meta)


def load(archive, dev):
    if digest(archive) != data_rank.SHA:
        raise ValueError('Wrong archive')
    with ZipFile(archive) as z:
        raw = np.fromstring(z.read('ml-1m/ratings.dat').replace(b'::', b' '), sep=' ', dtype=np.int32)
    return split(raw.reshape(-1, 4), dev)


def catalog(data, seed):
    triples = data_rank.triples(data, seed, 6*len(data['pairs']))
    return online_rank.pretrain(data['n_users'], data['n_items'], seed, FIXED, triples)


def ordering(data):
    freq = np.bincount(data['pairs'][:, 1], minlength=data['n_items'])
    return np.argsort(-freq, kind='stable').astype(np.int32)


def observations(data, seed):
    # Four uniform negatives per event with replacement, excluding the
    # current and already consumed positives only. No access to targets.
    hist = data['history']
    users = hist[:, 0]
    count = len(hist)//UPDATES
    position = np.empty((count, data['n_items']), np.int32)
    position.fill(len(hist))
    position[users, hist[:, 1]] = np.arange(len(hist))
    events = np.empty((len(hist), 6), np.int32)
    events[:, :2] = hist
    row, col = np.indices((len(hist), 4), dtype=np.int32).reshape(2, -1)
    rng = np.random.default_rng(seed+40000)
    while len(row):
        picks = rng.integers(data['n_items'], size=len(row), dtype=np.int32)
        ok = position[users[row], picks] > row
        events[row[ok], 2+col[ok]] = picks[ok]
        row, col = row[~ok], col[~ok]
    return events


def squares():
    rng = np.random.default_rng(67124)
    plans = []
    k = len(METHODS)
    base = np.array([(-1)**(i+1)*((i+1)//2) for i in range(k)])
    for _ in range(2):
        orders = {}
        for cad in CADENCES:
            names = rng.permutation(METHODS)
            orders[cad] = [names[(base+r) % k].tolist() for r in rng.permutation(k)]
        for i in range(k):
            plans.append([(int(c), orders[c][i]) for c in rng.permutation(CADENCES)])
    return plans


def first(hist, threshold, cadence):
    for j, total in enumerate(hist, 1):
        if total >= threshold:
            return j
    return 0


def freeze(traces, n):
    # Last-window HR determines one operational target for every cadence.
    threshold = max(1, math.floor(.8*np.median([v[-1] for v in traces])))
    late = {}
    for c in CADENCES:
        selected = []
        for v in traces:
            path = v[c//CADENCES[0]-1::c//CADENCES[0]]
            if len(v)*CADENCES[0] % c:
                path = path+[v[-1]]
            selected.append(first(path, threshold, c))
        if sum(x > 0 for x in selected) < len(traces)*.75:
            raise ValueError('Pilot could not establish sufficient crossings')
        anchor = min(x for x in selected if x)
        late[str(c)] = dict(first=selected, start=anchor)
    return dict(threshold=[threshold, n], late=late)


def transfer(pilot, n, cad):
    num, den = pilot['plan']['threshold']
    anchor = pilot['plan']['late'][str(cad)]['start']
    # The first scheduled check at or just before the corresponding event fraction.
    return (num*n+den-1)//den, 1 + ((anchor-1)*n)//den


def develop(data, out):
    times, traces = [], []
    for seed in PILOTS:
        start = clock()
        items, events = catalog(data, seed), observations(data, seed)
        model = online_rank.Engine(items, seed, data['targets'], ordering(data), FIXED, 'Dirty')
        series = []
        for offset in range(0, len(events), CADENCES[0]):
            model.advance(events[offset:offset+CADENCES[0]])
            series.append(model.check(1)['hits'])
        assert min(series) >= 0
        times.append(clock()-start)
        traces.append(series)
        print('Development', seed, series[0], series[-1], flush=True)
    plan = freeze(traces, len(data['targets']))
    save(out, dict(meta=data['meta'], env=config(), ns=times, counts=traces, plan=plan))



def dispatch(name, late):
    method = name.removeprefix('Late')
    base = {'Jump':'Dirty', 'Wait':'Lazy'}.get(method, method)
    return base, late if name.startswith('Late') else 1, method in ('Jump','Wait','Reserve')


def run(data, seed, items, events, name, target, cadence, late):
    base, anchor, skip = dispatch(name, late)
    start = clock()
    ranking = ordering(data)
    ranked = clock()
    engine = online_rank.Engine(items, seed, data['targets'], ranking, FIXED, base)
    ready = clock()
    result = stream.run(engine, events, target, cadence, anchor, skip)
    stop = clock()
    return dict(**result, ns=stop-start, ranking_ns=ranked-start, setup_ns=ready-ranked)


def verify(record, pilot, ordered):
    n = pilot['meta']['evaluation']
    for info, (cad, methods) in zip(record['trials'], ordered, strict=True):
        target, late = transfer(pilot, n, cad)
        assert info['cadence'] == cad and (info['target'], info['late']) == (target, late)
        assert list(info['runs']) == methods
        steps = math.ceil(n*UPDATES/cad)
        ref = info['runs']['Census']['hit']
        for name, r in info['runs'].items():
            policy, start, skip = dispatch(name, late)
            assert r['hit'] == (ref if start == 1 else info['late_reference'])
            assert (not r['hit']) or start <= r['hit'] <= steps
            stop = r['hit'] or steps
            assert r['events'] == min(n*UPDATES, stop*cad)
            assert r['checks']+r['inferred'] == stop-start+1
            assert skip or r['inferred'] == 0
            assert 0 < r['setup_ns']+r['ranking_ns'] < r['ns']
            assert 0 <= r['reused'] <= r['rows'] <= r['checks']*n
            if policy == 'Census':
                assert r['rows'] == r['checks']*n
            if start > 1 and r['hit']:
                assert ref and ref <= r['hit']


def evaluate(data, pilot_path, out):
    p = json.loads(pilot_path.read_text())
    assert p['env'] == config() and p['meta'] == data['meta']
    n = len(data['targets'])
    with out.open('x') as f:
        for seed, ordered in zip(SEEDS, squares(), strict=True):
            start = clock()
            items = catalog(data, seed)
            fitted = clock()
            events = observations(data, seed)
            streamed = clock()
            trials = []
            for cad, methods in ordered:
                target, late = transfer(p, n, cad)
                runs = {m: run(data, seed, items, events, m, target, cad, late) for m in methods}
                ref = run(data, seed, items, events, 'LateCensus', target, cad, late)
                trials.append(dict(cadence=cad, target=target, late=late, runs=runs,
                                   late_reference=ref['hit']))
            rec = dict(pilot=digest(pilot_path), seed=seed, catalog_ns=fitted-start,
                       preparation_ns=streamed-fitted, trials=trials)
            f.write(json.dumps(rec, separators=(',', ':'))+'\n')
            f.flush()
            os.fsync(f.fileno())
            print('Completed block', seed, flush=True)
            verify(rec, p, ordered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('develop', 'evaluate'))
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', type=Path)
    arg = parser.parse_args()
    if not __debug__ or arg.out.exists() or any(v != '1' for v in config()['threads'].values()):
        parser.error('Assertions, single threading, new file required')
    with tempfile.TemporaryDirectory() as d:
        online_rank.build(Path(d)/'online.dylib')
        stream.build(Path(d)/'stream.dylib')
        data = load(arg.archive, arg.phase == 'develop')
        if arg.phase == 'develop':
            develop(data, arg.out)
        elif arg.pilot:
            evaluate(data, arg.pilot, arg.out)
        else:
            parser.error('Specify a pilot file')


if __name__ == '__main__':
    main()
