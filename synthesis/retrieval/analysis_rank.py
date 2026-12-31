"""Verify aggregate receipts and reproduce the prespecified comparisons."""
import json
from pathlib import Path

import numpy as np

from study import ARMS, BASE, EVAL, HERE, STEPS, choose, digest, layouts, verify


def read(pilot_path=HERE/'pilot.json', raw_path=HERE/'results.jsonl'):
    p = json.loads(pilot_path.read_text())
    for name, sha in p['environment']['sources'].items():
        if digest(HERE/name) != sha:
            raise ValueError(f'Source changed: {name}')
    paths = layouts(np.concatenate(p['traces']), p['threshold'][0], p['grid'])
    check = choose(p['bench'], paths, p['meta']['evaluation']/p['meta']['development'])
    assert json.loads(json.dumps(check['plans'])) == p['plans']
    records = [json.loads(row) for row in raw_path.read_text().splitlines()]
    assert [r['seed'] for r in records] == EVAL
    for r in records:
        assert digest(pilot_path) == r['pilot_sha256']
        verify(r, p)
    return p, records


def metrics(records, name):
    runs = [r['runs'][name] for r in records]
    return dict(setup=np.array([v['setup'] for v in runs], float),
                train=np.array([sum(v['train']) for v in runs], float),
                score=np.array([sum(c['ns'] for c in v['checks']) for v in runs], float),
                checks=np.array([len(v['checks']) for v in runs]),
                pairs=np.array([sum(c['pairs'] for c in v['checks']) for v in runs]),
                step=np.array([v['hit'] or 0 for v in runs]),
                success=np.array([v['hit'] is not None for v in runs], int),
                total=np.array([v['total'] for v in runs], float))


def saving(ta, sa, tb, sb):
    return 100*(1-ta*sb/(tb*sa)) if sa and sb else None


def contrast(a, b, idx, streams, eligible):
    ta, tb = a['total'], b['total']
    sa, sb = a['success'], b['success']
    va, vb = sa[idx].sum(axis=1), sb[idx].sum(axis=1)
    values = 100*(1-ta[idx].sum(axis=1)*vb/(tb[idx].sum(axis=1)*np.maximum(va, 1)))
    defined = (va > 0) & (vb > 0)
    low = np.quantile(np.where(defined, values, -np.inf), .0025, method='lower')
    high = np.quantile(np.where(defined, values, np.inf), .9975, method='higher')
    lost = int(((sb > 0) & (sa == 0)).sum())
    point = saving(ta.sum(), sa.sum(), tb.sum(), sb.sum())
    both = (sa > 0) & (sb > 0)
    return dict(percent=point, low=float(low) if np.isfinite(low) else None,
                high=float(high) if np.isfinite(high) else None, lost=lost,
                incl_stream=saving((ta+streams).sum(), sa.sum(), (tb+streams).sum(), sb.sum()),
                score_only=saving(a['score'].sum(), sa.sum(), b['score'].sum(), sb.sum()),
                wins=int((both & (ta < tb)).sum()),
                gate=bool(eligible and point is not None and point >= 3 and low > 0 and lost == 0))



def calculate(p, rec):
    data = {n: metrics(rec, n) for n in ARMS}
    base = data['Full']['step']
    eligible = int((base > 0).sum()) >= 21
    streams = np.array([r['stream_ns'] for r in rec], float)
    table = {}
    for n, a in data.items():
        h = int(a['success'].sum())
        if n in BASE + ['Flex']:
            assert (a['step'] == base).all()
        assert ((a['step'] == 0) | ((base > 0) & (base <= a['step']))).all()
        table[n] = dict(hits=h, first=int(((base > 0) & (a['step']==base)).sum()),
                        checks=int(a['checks'].sum()), pairs=int(a['pairs'].sum()),
                        delay=int(np.maximum(0, a['step']-base).sum()),
                        steps=int(np.where(a['step'] > 0, a['step'], STEPS).sum()))
        for col in ['setup', 'train', 'score', 'total']:
            table[n][col] = a[col].sum()/1e6/h if h else None
        table[n]['pilot_charged'] = ((a['total'].sum()+p['policy_ns'])/1e6/h if h else None)
        table[n]['stream_charged'] = ((a['total'].sum()+streams.sum())/1e6/h if h else None)
    pairs = [('Flex', n) for n in BASE[:-2]] + [('FlexLate','Late'),('FlexSubset','Subset')]
    idx = np.random.default_rng(66117).integers(len(rec), size=(50000, len(rec)))
    primary = {a+' vs '+b: contrast(data[a], data[b], idx, streams, eligible) for a, b in pairs}
    exploratory = {a+' vs '+b: contrast(data[a], data[b], idx, streams, eligible)
                   for a, b in [('Nested','Inner'), ('Priority','Nested'), ('Double','RawDouble'),
                                ('Row','RawRow'), ('Flex','Late'), ('Flex','Subset')]}
    return dict(eligible=eligible, table=table, primary=primary, exploratory=exploratory,
                pilot_s=p['policy_ns']/1e9, rate_s=p['common_tuning_ns']/1e9,
                price_per_stream_ms=streams.mean()/1e6,
                target=rec[0]['target'], verified=sum(x['checks'] for x in table.values()),
                rows=len(rec)*len(ARMS), first=base.tolist())


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    print(json.dumps(calculate(*read()), indent=2, allow_nan=False))
