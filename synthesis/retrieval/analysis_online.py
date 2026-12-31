"""Replay the online decisions and recompute paired intervals, without fitting."""
import json

import numpy as np

from personalize import CADENCES, METHODS, SEEDS, ROOT, digest, freeze, squares, verify


def read():
    anchor = ROOT/'anchor.json'
    pilot = json.loads(anchor.read_bytes())
    for name, sha in pilot['env']['sources'].items():
        assert digest(ROOT/name) == sha
    assert freeze(pilot['counts'], pilot['meta']['development']) == pilot['plan']
    records = [json.loads(row) for row in (ROOT/'replay.jsonl').read_text().splitlines()]
    assert [r['seed'] for r in records] == SEEDS
    for r, order in zip(records, squares(), strict=True):
        assert r['pilot'] == digest(anchor)
        verify(r, pilot, order)
    return pilot, records


def compare(a, b, idx, eligible):
    sa, sb = a['success'], b['success']
    ta, tb = a['time'], b['time']
    va, vb = sa[idx].sum(1), sb[idx].sum(1)
    sim = 100*(1-ta[idx].sum(1)*vb/(tb[idx].sum(1)*np.maximum(va, 1)))
    defined = (va > 0) & (vb > 0)
    lo = np.quantile(np.where(defined, sim, -np.inf), .0015, method='lower')
    hi = np.quantile(np.where(defined, sim, np.inf), .9985, method='higher')
    lost = int((sb & ~sa).sum())
    pct = {}
    for name in ('time','prepared','whole'):
        pct[name] = (100*(1-a[name].sum()*sb.sum()/(b[name].sum()*sa.sum()))
                     if sa.any() and sb.any() else None)
    ok = (eligible and not lost and pct['time'] is not None and pct['time'] >= 3 and lo > 0)
    return dict(**pct, lower=float(lo) if np.isfinite(lo) else None,
                upper=float(hi) if np.isfinite(hi) else None, gate=bool(ok),
                wins=int(((ta < tb) & sa & sb).sum()), lost=lost)


def calculate(p, records):
    idx = np.random.default_rng(68217).integers(len(records), size=(50000, len(records)))
    fit = np.array([r['catalog_ns'] for r in records], float)/1e6
    prep = np.array([r['preparation_ns'] for r in records], float)/1e6
    summary = dict(catalog_ms=fit.mean(), stream_ms=prep.mean(), pilot_s=sum(p['ns'])/1e9,
                   rows=len(records)*len(CADENCES)*len(METHODS), decisions={})
    for cad in CADENCES:
        trials = [next(v for v in r['trials'] if v['cadence']==cad) for r in records]
        census = np.array([v['runs']['Census']['hit'] for v in trials])
        eligible = int((census > 0).sum()) >= 21
        tab, data = {}, {}
        for name in METHODS:
            runs = [v['runs'][name] for v in trials]
            wall = np.array([r['ns'] for r in runs], float)/1e6
            step = np.array([r['hit'] for r in runs])
            hits = int((step > 0).sum())
            amounts = dict(time=wall, prepared=wall+prep, whole=wall+prep+fit)
            data[name] = dict(**amounts, success=step > 0)
            meas = {key:val.sum()/hits if hits else None for key, val in amounts.items()}
            totals = {key:sum(r[key] for r in runs) for key in
                      ('checks','inferred','events','rows','pairs','reused','ranking_ns','setup_ns')}
            tab[name] = dict(**meas, **totals, hits=hits,
                             first=int(((step == census) & (step > 0)).sum()))
        for trial in trials:
            wait, lazy = (trial['runs'][n] for n in ('Wait', 'Lazy'))
            for key in ('hit','events','pairs','rows','reused'):
                assert wait[key] == lazy[key]
            assert wait['checks']+wait['inferred'] == lazy['checks']
        primary = {b:compare(data['Wait'],data[b],idx,eligible)
                   for b in ('Dirty','Stack','Jump','EagerWitness')}
        primary['LateJump'] = compare(data['LateWait'], data['LateJump'],idx,eligible)
        extra = {b:compare(data['Wait'],data[b],idx,eligible) for b in METHODS
                 if not b.startswith('Late') and b != 'Wait' and b not in primary}
        summary['decisions'][str(cad)] = dict(eligible=eligible, target=trials[0]['target'],
            late=trials[0]['late'], table=tab, primary=primary, descriptive=extra)
    return summary


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    print(json.dumps(calculate(*read()), indent=2, allow_nan=False))
