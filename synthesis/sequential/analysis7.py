"""Replay policies, verify logged statistics, and estimate paired contrasts."""
import argparse
import itertools
import json

import numpy as np
import study7 as s

HERE = s.HERE


def audit_plan():
    p = json.loads((HERE/'pilot.json').read_bytes())
    for file,digest in p['env']['files'].items():
        assert s.sha(HERE/file)==digest
    assert list(p['cells']) == [s.key(*args) for args in itertools.product(s.SETS,s.DEPTHS,s.ORDERS)]
    for key,cell in p['cells'].items():
        c = 100 if key.startswith('cifar') else 200
        paths = np.array(cell['paths'])
        assert paths.shape==(6,24*c+1)
        assert s.gains(paths,10*c)==(cell['gain'],cell['hits'])
        late = min((v for v in cell['hits'] if v>0),default=1)
        assert late==cell['late']
        for field,value in s.select(cell['rows'],late).items():
            assert value==cell[field]
        for name,options in cell['rows'].items():
            first,mode,width,cut = cell['plans'][name]
            assert len(options)==3 and width in s.WIDTHS
            if mode:
                assert sorted(o['cutoff'] for o in options)==list(s.CUTS)
                assert all(o['width']==width==cell['plans'][name.replace(s.MODES[mode],'Block')][2]
                           for o in options)
            else:
                assert sorted(o['width'] for o in options)==list(s.WIDTHS)
            for option in options:
                for path,r in zip(paths,option['runs'],strict=True):
                    assert path[0]==r['initial'] and r['target']==min(c*10,path[0]+cell['gain'])
                    assert s.crossing(path,r['target'],first)==r['hit']
                    assert r['ns']>0
    return p


def audit_runs(p):
    rows = {k:[] for k in p['cells']}
    digest = s.sha(HERE/'pilot.json')
    orders = s.orders()
    stamps = {}
    for line in (HERE/'results.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['cell']
        name,depth,_ = key.split('-')
        stamp = row['meta']
        tag = f'{name}-{depth}'
        assert stamp==stamps.setdefault(tag,stamp)
        assert (name,int(depth),'evaluate')==(stamp['dataset'],stamp['depth'],stamp['phase'])
        assert stamp['source_sha256']==p['env']['files']['features.py']
        assert stamp['total_ns']>0 and row['schedule_ns']>0 and row['freeze']==digest
        cell = p['cells'][key]
        i = len(rows[key])
        assert row['seed']==s.TEST[i] and list(row['runs'])==orders[i]
        path = np.array(row['truth'])
        c = 100 if name=='cifar100' else 200
        assert path.shape==(24*c+1,) and path.min()>=0 and path.max()<=40*c
        for arm,r in row['runs'].items():
            first = cell['plans'][arm][0]
            assert row['checked'][arm]==0
            assert r['initial']==path[0] and r['target']==min(40*c,path[0]+4*cell['gain'])
            assert s.crossing(path,r['target'],first)==r['hit']
            end = r['hit'] if r['hit']>0 else len(path)-1
            assert r['views']+r['skipped']==end-first+1 and end<=r['built']<len(path)
            assert r['columns']>=c and r['ns']>=r['init_ns']>0 and 0<=r['plan_ns']<r['ns']
        rows[key].append(row)
    assert all(len(group)==18 for group in rows.values())
    return rows


def percent(x,y):
    return 100*(1-np.sum(x)/np.sum(y))


def contrast(x,y,hits,idx):
    """Same-start trajectories have identical successes. Ratios cancel their count."""
    if not np.any(hits):
        return np.nan, -np.inf, np.inf
    values = 100*(1-x[idx].sum(1)/y[idx].sum(1))
    valid = hits[idx].any(1)
    lo = np.quantile(np.where(valid,values,-np.inf),.00075,method='lower')
    hi = np.quantile(np.where(valid,values,np.inf),.99925,method='higher')
    return percent(x,y),lo,hi


def divide(total,n):
    return np.sum(total)/n if n else np.inf


def analyze(p,rows):
    idx = np.random.Generator(np.random.PCG64(72009)).integers(18,size=(50000,18))
    arms,comparisons,predictions = [],[],[]
    for key,data in rows.items():
        plan = p['cells'][key]
        tag = key.rsplit('-',1)[0]
        cold = (data[0]['meta']['total_ns']+p['inputs'][tag]['total_ns'])/1e6
        times,indices = {},{}
        for arm in s.RULES:
            def vec(field):
                return np.array([r['runs'][arm][field] for r in data])
            times[arm] = t = (vec('ns')+np.array([r['schedule_ns'] for r in data]))/1e6
            indices[arm] = steps = vec('hit')
            success = np.sum(steps>0)
            wrong = np.sum(steps!=indices['Block'])
            lost = np.sum((steps<0)&(indices['Block']>0))
            arms.append(dict(key=key, arm=arm, ms=divide(t,success),
                             cold=divide(t+cold,success)/1000, success=success, wrong=wrong,
                             lost=lost, cols=vec('columns').mean(), visits=vec('views').mean(),
                             jumps=vec('jumps').mean(), plan=vec('plan_ns').mean()/1e6,
                             init=vec('init_ns').mean()/1e6, checks=int(sum(vec('views'))+18)))
        for regime in ('','Late'):
            candidate = regime+'Envelope'
            wins = []
            x = times[candidate]
            forecast = plan['forecasts'][candidate]
            hits = indices[candidate]>0
            for control in (regime+'Block',regime+'Winner'):
                assert np.array_equal(indices[control],indices[candidate])
                y = times[control]
                point,lo,hi = contrast(x,y,hits,idx)
                passed = bool(np.sum(indices['Block']>0)>=15 and point>=3.0 and lo>0)
                comparisons.append(dict(key=key,candidate=candidate,control=control,point=point,
                                        lo=lo,hi=hi,passed=passed,cold=percent(x+cold,y+cold)))
                wins.append(passed)
            base = forecast['base']
            obs = percent(x,times[base]) if np.any(hits) else np.nan
            best = min((regime+'Block',regime+'Winner'),key=lambda m:sum(times[m]))
            predictions.append(dict(key=key,candidate=candidate,base=base,best=best,
                                    forecast=forecast['percent'],observed=obs,error=obs-forecast['percent'],
                                    correct=bool(forecast['use']==(obs>=3)),wins=all(wins)))
    return arms,comparisons,predictions


def report(p,arms,comparisons,preds):
    yield '# Frozen-feature first crossings\n'
    yield ('Regenerate with \x60python analysis7.py --write\x60 in this directory. '
           'See [design](PROTOCOL.md), [frozen choices](pilot.json) and [attempts](results.jsonl). '
           'All times refer to this machine. Positive savings favor Envelope. '
           'Late starts solve a relaxed problem and can report a later checkpoint.\n')
    yield (f"{len(arms)*18} attempts, {sum(a['checks'] for a in arms):,} checked counts including "
           f"the initial states and zero logged discrepancies against the cached full trajectory. "
           f"The eight development searches together took {sum(v['pilot_ns'] for v in p['cells'].values())/1e9:.2f} s "
           "after feature extraction. Tuning is a one-time cost outside the per-attempt clock.\n")
    yield '## Primary comparisons\n'
    yield ('Paired savings in time per success, 50,000 draws of 18 matched starts. '
           '99.85% percentile intervals rounded outward by quantile index. '
           'A regime wins only if it passes both controls. Cold adds the recorded cost '
           'of both extraction jobs to each attempt, including development images and duplicate startup.\n')
    yield '| Cell | Envelope vs | Head % | Lower % | Upper % | Pass | Cold % |'
    yield '|---|---|---:|---:|---:|---|---:|'
    for r in comparisons:
        yield '| {key} | {control} | {point:.2f} | {lo:.2f} | {hi:.2f} | {passed} | {cold:.4f} |'.format(**r)
    yield '\n## Forecast transfer\n'
    yield ('Signed error is observed minus forecast in percentage points against the frozen comparator. '
           'Best control uses evaluation timings for description only. Correct compares the two '
           '3% point decisions. Pass both adds uncertainty and both controls.\n')
    yield '| Cell | Comparator | Best control | Forecast % | Observed % | Error | Correct | Pass both |'
    yield '|---|---|---|---:|---:|---:|---|---|'
    for r in preds:
        yield ('| {key} | {base} | {best} | {forecast:.2f} | {observed:.2f} | {error:.2f} | '
               '{correct} | {wins} |').format(**r)
    for mode in ('Envelope','LateEnvelope'):
        sub = [r for r in preds if r['candidate']==mode]
        yield (f"\n{mode} passed both in {sum(r['wins'] for r in sub)}/8. "
               f"Recommendations correct in {sum(r['correct'] for r in sub)}/8. "
               f"Mean absolute error {np.mean([abs(r['error']) for r in sub]):.2f} percentage points.")
    yield '\n## All methods\n'
    yield ('Costs divide all attempt time by successes. Different is the number of outcomes '
           'different from full-grid Block, lost counts a full-grid success ending in failure. '
           'The remaining five columns are per-attempt means. Columns include initial scores '
           'and speculation. Visits exclude the initial score. Planning measures expiry calculations. '
           'Initialization and planning are included in the head bill.\n')
    yield '| Cell | Arm | Hits | Different | Lost | Head ms | Cold s | Columns | Visits | Jumps | Init ms | Plan ms |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    for r in arms:
        yield ('| {key} | {arm} | {success} | {wrong} | {lost} | {ms:.3f} | {cold:.3f} | '
               '{cols:.1f} | {visits:.1f} | {jumps:.2f} | {init:.3f} | {plan:.3f} |').format(**r)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    ap = argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    args = ap.parse_args()
    p = audit_plan()
    results = analyze(p,audit_runs(p))
    content = '\n'.join(report(p,*results))+'\n'
    if args.write:
        (HERE/'REPORT.md').write_text(content)
    else:
        print(content,end='')


if __name__=='__main__':
    main()
