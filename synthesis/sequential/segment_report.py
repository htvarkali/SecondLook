"""Compute the 48 planned contrasts and the relaxed timing comparison."""
import argparse
import itertools
import json
import numpy as np
import analysis7 as a
import segments as m
import study7 as s

HERE = s.HERE
CELLS = [f'{d}-{k}' for d,k in itertools.product(s.SETS,s.DEPTHS)]


def inputs():
    p = a.audit_plan()
    original = a.audit_runs(p)
    charges = {tag:(p['inputs'][tag]['total_ns']+
                    original[tag+'-mixed'][0]['meta']['total_ns'])/1e6 for tag in CELLS}
    rows = {(tag,g):[] for tag in CELLS for g in m.STREAMS}
    stream_orders = list(itertools.permutations(m.STREAMS))
    width_order = list(m.orders())
    for i,line in enumerate((HERE/'series.jsonl').read_text().splitlines()):
        x = json.loads(line)
        tag,g = x['tag'],x['stream']
        j = len(rows[tag,g])
        assert tag==CELLS[i//72] and x['seed']==m.SEEDS[j]
        assert (g,j)==(stream_orders[(i//3)%6][i%3],(i//3)%24)
        assert list(x['runs'])==width_order[j] and x['schedule_ns']>0
        c = 100 if tag.startswith('cifar') else 200
        path = np.array(x['truth'])
        assert path.shape==(c*24+1,) and 0<=path.min()<=path.max()<=c*40
        ev = m.schedule(c,x['seed'],g)
        assert x['changes']==1+int(np.sum(np.diff(ev[c:]//30)!=0))
        gain,plans = m.config(p,tag,g)
        for name,r in x['runs'].items():
            first = plans[name][0]
            assert x['checked'][name]==0 and r['initial']==path[0]<r['target']==min(40*c,path[0]+gain)
            assert r['hit']==s.crossing(path,r['target'],first)
            end = r['hit'] if r['hit']>0 else len(path)-1
            assert r['views']+r['skipped']==end-first+1 and end<=r['built']<len(path)
            assert r['columns']>=c and r['ns']>=r['init_ns']>0 and 0<=r['plan_ns']<r['ns']
            if x['changes']*2>c*24 and name in ('Segment','Rank'):
                assert r['jumps']==0 and r['columns']==x['runs']['Block']['columns']
        rows[tag,g].append(x)
    assert all(len(v)==24 for v in rows.values())
    return charges,rows


def analyze():
    cold,rows = inputs()
    idx = np.random.Generator(np.random.PCG64(73177)).integers(24,size=(100000,24))
    details,results = [],[]
    for (tag,stream),xs in rows.items():
        key = f'{tag}-{stream}'
        indices,times = {},{}
        for arm in m.ARMS:
            def field(k):
                return np.array([x['runs'][arm][k] for x in xs])
            indices[arm] = hits = field('hit')
            times[arm] = t = (field('ns')+np.array([x['schedule_ns'] for x in xs]))/1e6
            n = np.sum(hits>0)
            details.append(dict(key=key,arm=arm,success=n,diff=np.sum(hits!=indices['Block']),
                                lost=np.sum((hits<0)&(indices['Block']>0)),ms=a.divide(t,n),
                                cold=a.divide(t+cold[tag],n)/1000,cols=field('columns').mean(),
                                visits=field('views').mean(),jumps=field('jumps').mean(),
                                init=field('init_ns').mean()/1e6,plan=field('plan_ns').mean()/1e6,
                                checks=int(field('views').sum()+len(xs))))
        x = times['Segment']
        ok = indices['Segment']>0
        valid = ok[idx].any(1)
        xx = x[idx].sum(1)
        for control in m.ARMS[:4]:
            assert np.array_equal(indices['Segment'],indices[control])
            y = times[control]
            d = 100*(1-xx/y[idx].sum(1))
            lo = np.quantile(np.where(valid,d,-np.inf),.0005,method='lower')
            hi = np.quantile(np.where(valid,d,np.inf),.9995,method='higher')
            point = a.percent(x,y) if np.any(ok) else np.nan
            results.append(dict(key=key,stream=stream,control=control,point=point,lo=lo,hi=hi,
                                passed=bool(ok.sum()>=20 and point>=3 and lo>0),
                                cold=a.percent(x+cold[tag],y+cold[tag]) if np.any(ok) else np.nan))
    return details,results


def report(details,results):
    yield '# Repeated class updates\n'
    yield ('[Protocol and policy](FOLLOWUP.md) · [Raw records](series.jsonl) · [Analysis](segment_report.py). '
           'Recreate this file with \x60python segment_report.py --write\x60. '
           'Each cell reuses an earlier panel with new matched draws. These are short '
           'head-training clocks, conditional on cached inputs and a known list of training labels.\n')
    yield (f"{len(details)*24:,} attempts. All {sum(r['checks'] for r in details):,} checks including "
           "initial counts matched the reference according to the log. All decisions agree at the "
           "corresponding start. Compared with full-grid Block, LateBlock changed "
           f"{sum(r['diff'] for r in details if r['arm']=='LateBlock')} of 288 outcomes and lost "
           f"{sum(r['lost'] for r in details if r['arm']=='LateBlock')} successes.\n")
    yield '## Planned comparisons\n'
    yield ('Positive percentages favor Segment. Intervals use 100,000 paired resamples and 99.9% '
           'coverage per contrast before considering multiplicity. Passing requires a positive '
           'lower bound, at least 3% savings and at least 20 successes. Cold recharges both feature '
           'jobs per attempt as in the [first study](REPORT.md).\n')
    yield '| Cell | Comparator | Head % | Lower % | Upper % | Pass | Cold % |'
    yield '|---|---|---:|---:|---:|---|---:|'
    for r in results:
        yield '| {key} | {control} | {point:.2f} | {lo:.2f} | {hi:.2f} | {passed} | {cold:.4f} |'.format(**r)
    for section in ('all',*m.STREAMS):
        groups = [results[i:i+4] for i in range(0,len(results),4)
                  if section=='all' or results[i]['stream']==section]
        def passed(n):
            return sum(all(r['passed'] for r in group[:n]) for group in groups)
        yield (f"\n{section.capitalize()} passed all four in {passed(4)}/{len(groups)} cells "
               f"and the three earlier exact controls in {passed(3)}/{len(groups)}.")
    yield '\n## All methods\n'
    yield ('Head milliseconds and cold seconds include failures and divide by the number of hits. '
           'Different is versus exact Block. Other columns are per-attempt means. Columns include '
           'the initial score and speculative products. Visits exclude the initial score. '
           'Initialization and bound calculation (plan) are components of the charged clock. '
           'The separate late-start comparator can return a different first checkpoint.\n')
    yield '| Cell | Arm | Hits | Different | Lost | Head ms | Cold s | Columns | Visits | Jumps | Init ms | Plan ms |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    for r in details:
        yield ('| {key} | {arm} | {success} | {diff} | {lost} | {ms:.3f} | {cold:.3f} | '
               '{cols:.1f} | {visits:.1f} | {jumps:.2f} | {init:.3f} | {plan:.3f} |').format(**r)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    text='\n'.join(report(*analyze()))+'\n'
    if parser.parse_args().write:
        (HERE/'SEGMENTS.md').write_text(text)
    else:
        print(text,end='')
