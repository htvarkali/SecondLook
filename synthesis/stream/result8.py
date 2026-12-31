"""Reproduce and audit the minimum-product follow-up."""
from hashlib import sha256
import json

import numpy as np

import floor8 as study
import report8
import study8 as s

CONTROLS = (*report8.EXACT,'Demand','DemandRank')


def check(raw):
    if not __debug__:
        raise RuntimeError('enable assertions')
    frozen = json.loads(study.LOCK.read_bytes())
    assert raw['lock']==sha256(study.LOCK.read_bytes()).hexdigest()
    assert frozen==study.plan()
    assert raw['meta']['sources']==s.metadata()['sources']
    for dataset,n in [('har',2947),('isolet',1559)]:
        table = raw[dataset]
        lock = frozen['data'][dataset]
        assert table['n']==n and table['goal']==(n*lock['pct']+99)//100
        expected = [(i,c) for i in study.SEEDS for c in s.scheduled(list(s.CELLS),i)]
        assert [(r['seed'],r['cell']) for r in table['rows']]==expected
        for row in table['rows']:
            ordered,stride = s.CELLS[row['cell']]
            assert list(row['runs'])==s.scheduled(study.ARMS,row['seed']+stride*10000+int(ordered)*1000)
            counts = row['counts']
            assert len(counts)==s.STEPS//stride
            hit = next((j for j,v in enumerate(counts,1) if v>=table['goal']),0)
            endpoint = hit or len(counts)
            assert all(0<=v<=n for v in counts[:endpoint]) and all(v==-1 for v in counts[endpoint:])
            choices = lock['cells'][row['cell']]
            for name,rec in row['runs'].items():
                cfg,start,full = choices[name]
                if name!='Delay' or hit*stride>=start or not hit:
                    s.verify(rec,(hit*stride,counts[hit-1] if hit else 0))
                elif rec['hit']:
                    assert start<=rec['hit']<=s.STEPS and rec['correct']>=table['goal']
                assert rec['hit']%stride==0
                assert rec['checks']==(rec['hit'] or s.STEPS)//stride-(start-1)//stride
                assert 0<rec['seen']<=n*rec['checks'] and 0<=rec['sort_ns']<rec['ns']
                assert 0<rec['dense']<=rec['seen'] and rec['pairs']>=rec['propagated']>=0
                if full or not cfg[0]:
                    assert rec['seen']==n*rec['checks']
                if name in ('Demand','DemandRank'):
                    assert rec['pairs']==rec['propagated']
            for name in ('Window','Immediate','Cut'):
                same = 'DemandRank' if choices[name][0][2] else 'Demand'
                if choices[name][0][0]==128:
                    assert row['runs'][name]['seen']==row['runs'][same]['seen']
                    assert report8.products(dataset,row['runs'][name])>=report8.products(dataset,row['runs'][same])


def rows_of(raw):
    check(raw)
    draws = np.random.default_rng(82400).integers(24,size=(100000,24))
    weights = np.stack([(draws==j).sum(1) for j in range(24)],axis=1)
    plan = json.loads(study.LOCK.read_bytes())['data']
    for dataset in s.DATASETS:
        for cell in s.CELLS:
            rows = [r['runs'] for r in raw[dataset]['rows'] if r['cell']==cell]
            times = np.array([[r[a]['ns'] for a in (*CONTROLS,'Window')] for r in rows])
            totals = {a:sum(r[a]['ns'] for r in rows) for a in study.ARMS}
            products = {a:sum(report8.products(dataset,r[a]) for r in rows) for a in study.ARMS}
            winner = min(CONTROLS,key=totals.get)
            save = 1-totals['Window']/totals[winner]
            w = weights @ times
            boot = 1-w[:,-1]/w[:,:-1].min(axis=1)
            low = float(np.quantile(boot,.05/6))
            hits = sum(r['Window']['hit']>0 for r in rows)
            changes = sum(r['Window']['hit']!=r['Delay']['hit'] for r in rows)
            same = 'DemandRank' if plan[dataset]['cells'][cell]['Window'][0][2] else 'Demand'
            yield dict(dataset=dataset,cell=cell,best=winner,save=save,low=low,hits=hits,
                       win=bool(save>=.05 and low>0 and hits>=12),changed=changes,match=same,
                       work=products['Window']/products[same]-1,time=1-totals['Window']/totals[same],
                       totals=totals,products=products)


def tables(raw):
    rows = list(rows_of(raw))
    lines = ['# A control that minimizes multiplication count','','## Training time including ranking','',
             'Each row totals milliseconds over 24 new starts on the M1. Only Delay may skip eligible checks.',
             '', '| Data | Cell | '+' | '.join(study.ARMS)+' |','|---|---|'+'---:|'*len(study.ARMS)]
    for r in rows:
        lines.append('| {dataset} | {cell} | '.format(**r)+' | '.join(
            f"{r['totals'][arm]/1e6:.2f}" for arm in study.ARMS)+' |')
    lines.extend(['','## Registered comparison','',
                  'Percentage time saved by Window relative to the fastest of seven exact controls. '
                  'The lower endpoint uses the 0.05/6 quantile. Changed counts Delay outcomes '
                  'that differ from the exact crossing or exhaustion.',
                  '', '| Data | Cell | Fastest control | Saved | Lower | Hits | Win | Changed |',
                  '|---|---|---|---:|---:|---:|---|---:|'])
    for r in rows:
        lines.append('| {dataset} | {cell} | {best} | {save:.2%} | {low:.2%} | {hits} | {win} | {changed} |'.format(**r))
    lines.extend(['','## Holding the ranking fixed','',
                  'Both policies visit the same rows. Extra work is Window’s percentage above the '
                  'minimum scalar multiplication count for validation matrix products. Time savings '
                  'include training and all in-loop costs. Positive values indicate faster Window.',
                  '', '| Data | Cell | Control | Minimum (billions) | Window (billions) | Extra work | Time saved |',
                  '|---|---|---|---:|---:|---:|---:|'])
    for r in rows:
        lines.append('| {dataset} | {cell} | {match} | {floor:.3f} | {window:.3f} | {work:.2%} | {time:.2%} |'.format(
            **r,floor=r['products'][r['match']]/1e9,window=r['products']['Window']/1e9))
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    print(tables(json.loads((s.HERE/'stress.json').read_bytes())),end='')
