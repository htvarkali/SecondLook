"""Verify repeated-use evidence and reconstruct the eight frozen contrasts."""
from hashlib import sha256
import argparse
import json
import numpy as np

import campaign7 as c
import study7 as s
import segments as m
from analysis7 import divide

DIR=s.HERE/'campaign'
CONTROLS=c.ARMS[:4]


def verify_meta(meta,name,classes):
    assert meta['charged_ns']>=meta['total_ns']>0
    assert meta['dataset']==name and meta['seed']==c.PANEL_SEED
    assert meta['phase']=='campaign' and meta['device']=='mps'
    assert meta['source_sha256']==s.sha(s.HERE/'features.py')
    assert meta['weights_sha256']==c.f.WEIGHTS[18][1]
    assert meta['archive_sha256']==c.f.ARCHIVES[name]
    for part,k in (('train',30),('test',40)):
        assert meta['groups'][part]['examples']==classes*k


def load(name):
    panel=100 if name=='cifar100' else 200
    p=json.loads((s.HERE/'pilot.json').read_bytes())
    rows=[json.loads(line) for line in (DIR/(name+'-paired.jsonl')).read_text().splitlines()]
    meta=rows.pop(0)
    verify_meta(meta,name,panel)
    for row,(seed,g,arms) in zip(rows,c.design(),strict=True):
        assert (row['seed'],row['g'],list(row['runs']))==(seed,g,arms) and row['checked']
        path=np.array(row['truth'],np.int32)
        assert 2<=len(path)<=24*panel+1 and 0<=path.min()<=path.max()<=40*panel
        if len(path)==24*panel+1:
            assert sha256(path.tobytes()).hexdigest()==row['full_sha256']
        gain,plans=m.config(p,name+'-18',g)
        last=0
        for a,r in row['runs'].items():
            first=plans[a][0]
            assert r['initial']==path[0] and r['target']==min(panel*40,path[0]+gain)
            assert r['hit']==s.crossing(path,r['target'],first)
            end=24*panel if r['hit']==-1 else r['hit']
            assert r['views']+r['skipped']==end-first+1
            assert end<=r['built']<=24*panel and r['columns']>=panel
            assert r['outer_ns']>=r['ns']>=r['init_ns']>0
            last=max(last,end)
        assert last==len(path)-1
    direct={}
    for arm in ('Segment','Rank'):
        rec=json.loads((DIR/f'{name}-{arm}.json').read_bytes())
        assert rec['arm']==arm
        verify_meta(rec['meta'],name,panel)
        for part in ('train','test'):
            for k in ('x_sha256','y_sha256','selection_sha256'):
                assert rec['meta']['groups'][part][k]==meta['groups'][part][k]
        for row,other in zip(rows,rec['runs'],strict=True):
            assert c.same_decision(other,row['runs'][arm])
        assert rec['elapsed_ns']>=rec['meta']['charged_ns']+sum(r['outer_ns'] for r in rec['runs'])
        direct[arm]=rec
    return meta,rows,direct


def analyze(name):
    meta,rows,direct=load(name)
    costs,hits={},{}
    fixed=meta['charged_ns']/1e9
    checks=0
    for arm in c.ARMS:
        receipts=[row['runs'][arm] for row in rows]
        costs[arm]=np.array([r['outer_ns'] for r in receipts])/1e9
        hits[arm]=np.array([r['hit'] for r in receipts])
        checks+=sum(r['views']+1 for r in receipts)
    diff=np.count_nonzero(hits['LateBlock']!=hits['Segment'])
    rng=np.random.Generator(np.random.PCG64(75957))
    ok=hits['Segment']>0
    # Regenerate the identical stream of PCG64 draws for each corpus.
    # Accumulate stratum totals independently to bound peak memory.
    boot={arm:np.full(50000,fixed) for arm in costs}
    valid=np.zeros(50000,dtype=bool)
    for g in c.FOLDS:
        ids=np.flatnonzero([row['g']==g for row in rows])
        assert len(ids)==200
        idx=ids[rng.integers(200,size=(50000,200))]
        valid|=ok[idx].any(1)
        for arm in costs:
            boot[arm]+=costs[arm][idx].sum(1)
    bills={arm:fixed+t.sum() for arm,t in costs.items()}
    comparisons=[]
    for arm in CONTROLS:
        assert np.array_equal(hits['Segment'],hits[arm])
        point=100*(1-bills['Segment']/bills[arm]) if ok.any() else np.nan
        draws=100*(1-boot['Segment']/boot[arm])
        lo=np.quantile(np.where(valid,draws,-np.inf),.003,method='lower')
        hi=np.quantile(np.where(valid,draws,np.inf),.997,method='higher')
        comparisons.append((arm,point,lo,hi,bool(point>=3 and lo>0 and ok.sum()>=540)))
    return checks,hits,costs,bills,fixed,diff,comparisons,direct


def report():
    yield '# Charging feature preparation once per 600 episodes\n'
    yield ('[Plan](CAMPAIGN.md) · [Measurements](campaign/) · [Code](campaign7.py) · '
           '[Analysis](campaign_report.py). Regenerate with \x60python campaign_report.py --write\x60. '
           'There are 7,200 paired fits and 2,400 additional fits in the separate direct checks. '
           'The latter repeat two arms on the same episodes. Only the 1,200 paired starts '
           'enter inference. Loads, queries and possible outcomes are shared within a corpus.\n')
    for name in s.SETS:
        checks,hits,costs,bills,fixed,diff,comparisons,direct=analyze(name)
        yield '## '+('CIFAR-100' if name=='cifar100' else 'Tiny ImageNet')+'\n'
        yield (f"All {checks:,} in-memory count checks including initial states matched the cached audit "
               f"according to the receipts. The exact methods agree on every outcome. LateBlock changed "
               f"{diff} of 600 decisions. The shared preparation charge was {fixed:.3f} s per method. "
               "Each episode's clock includes schedule generation, all training, planning and "
               "cleanup through return to Python.\n")
        yield '| Method | Hits | Episodes s | Charged s | ms per success |'
        yield '|---|---:|---:|---:|---:|'
        for arm in c.ARMS:
            n=np.sum(hits[arm]>0)
            yield (f'| {arm} | {n} | {costs[arm].sum():.3f} | {bills[arm]:.3f} | '
                   f'{divide(1000*bills[arm],n):.3f} |')
        yield ('\nSavings relative to each control. Positive favors Segment. Paired 99.4% '
               'percentile intervals condition on the observed common extraction charge. '
               'The decision requires at least 540 hits, a positive lower bound and at least 3% savings.\n')
        yield '| Control | Saved % | Lower % | Upper % | Pass |'
        yield '|---|---:|---:|---:|---|'
        for arm,point,lo,hi,passed in comparisons:
            yield f'| {arm} | {point:.3f} | {lo:.3f} | {hi:.3f} | {passed} |'
        yield '\n**Direct archive-to-answer check**\n'
        yield '| Method | New preparation s | Episodes s | Uninterrupted wall s |'
        yield '|---|---:|---:|---:|'
        for arm,x in direct.items():
            preparation=x['meta']['charged_ns']/1e9
            wall=x['elapsed_ns']/1e9
            yield f'| {arm} | {preparation:.3f} | {wall-preparation:.3f} | {wall:.3f} |'
        raw=100*(1-direct['Segment']['elapsed_ns']/direct['Rank']['elapsed_ns'])
        effect=f"saved {raw:.3f}%" if raw>=0 else f"took {-raw:.3f}% longer"
        yield (f"\nSegment {effect} compared with Rank by this separate clock. One trial per method "
               "includes a fresh extraction from local files. The fingerprints and non-timing "
               "receipts match the paired runs. No interval is attached to a single wall clock.\n")
    yield ('A corpus passes only when all four planned comparisons pass. The balanced mix and reuse '
           'horizon were constructed after earlier experiments. This check uses new records relative '
           'to those trials within familiar datasets. It does not test an unknown deployment mix, '
           'transfer to a second machine or training through an encoder.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    text='\n'.join(report())+'\n'
    if ap.parse_args().write:
        (s.HERE/'COSTS.md').write_text(text)
    else:
        print(text,end='')
