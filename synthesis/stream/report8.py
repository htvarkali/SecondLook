"""Recheck the freeze, decisions and paired comparisons from the three JSON files."""
import json
import math
from hashlib import sha256
import numpy as np

import study8 as s

EXACT = s.ARMS[:-2]


def weights():
    samples = np.random.Generator(np.random.PCG64(81300)).integers(24,size=(100000,24))
    return np.stack([(samples==j).sum(1) for j in range(24)],axis=1)


def freeze(pilot):
    for name in s.DATASETS:
        data = pilot[name]
        n = data['n']
        assert set(data['curves'])==set(map(str,s.DEV))
        assert data['pct']==max(1,96*sorted(max(v['counts']) for v in data['curves'].values())[2]//n)
        for cell,(_,cadence) in s.CELLS.items():
            info = data['cells'][cell]
            rows = info['rows']
            assert [r['seed'] for r in rows]==list(s.DEV)
            for key,values in s.lock(s.grid(cadence),rows).items():
                assert info[key]==values
            if not cell.startswith('file'):
                for row in rows:
                    cnt = np.array(data['curves'][str(row['seed'])]['counts'])
                    cnt[(np.arange(len(cnt))+1)%cadence!=0] = -1
                    assert s.crossing(cnt,math.ceil(n*data['pct']/100))==(row['hit'],row['correct'])


def audit(result,pilot):
    assert result['meta']['sources']==pilot['meta']['sources']
    for src,digest in result['meta']['sources'].items():
        assert sha256((s.HERE/src).read_bytes()).hexdigest()==digest
    assert sha256(s.PILOT.read_bytes()).hexdigest()==result['meta']['pilot']
    for name,n in [('har',2947),('isolet',1559)]:
        r = result[name]
        assert r['n']==n and r['goal']==math.ceil(pilot[name]['pct']*n/100)
        assert len(r['rows'])==len(s.CELLS)*len(s.TEST)
        for key,(ordered,cadence) in s.CELLS.items():
            info = pilot[name]['cells'][key]
            rows = [x for x in r['rows'] if x['name']==key]
            assert [x['seed'] for x in rows]==list(s.TEST)
            for row in rows:
                assert len(row['audit'])==s.STEPS//cadence
                assert all(0<=v<=n for v in row['audit'])
                expected = s.scheduled(s.ARMS,row['seed']+cadence*10000+int(ordered)*1000)
                assert list(row['runs'])==expected
                for arm,rec in row['runs'].items():
                    start = info['start'] if arm=='Delay' else 1
                    role = info['delay_arm'] if arm=='Delay' else arm
                    indices = [(i*cadence,v) for i,v in enumerate(row['audit'],1)
                               if i*cadence>=start and v>=r['goal']]
                    assert (rec['hit'],rec['correct'])==(indices[0] if indices else (0,0))
                    checks = (rec['hit'] or s.STEPS)//cadence-(start-1)//cadence
                    assert rec['checks']==checks and 0<rec['seen']<=n*checks
                    assert 0<rec['dense']<=rec['seen'] and rec['pairs']>=rec['propagated']>=0
                    assert 0<=rec['sort_ns']<rec['ns']
                    if role in ('Full','Dual','Eager'):
                        assert rec['seen']==n*checks
                    if role in ('Full','Cut'):
                        assert rec['seen']==rec['dense'] and rec['pairs']==0


def compare(times,draw_weights):
    """All rows matched. The benchmark identity can change in each resample."""
    totals = times.sum(axis=0)
    best = int(totals[:len(EXACT)].argmin())
    draws = draw_weights @ times
    stat = 1-draws[:,-2]/draws[:,:len(EXACT)].min(axis=1)
    return dict(best=EXACT[best],save=float(1-totals[-2]/totals[best]),
                low=float(np.quantile(stat,.05/12)),paired=int((times[:,-2]<times[:,best]).sum()),
                delay=float(1-totals[-2]/totals[-1]))


def describe(result, dataset, key, draw_weights):
    rows = [r for r in result[dataset]['rows'] if r['name']==key]
    n = result[dataset]['n']
    runs = [r['runs'] for r in rows]
    times = np.array([[r[a]['ns'] for a in s.ARMS] for r in runs])
    c = compare(times,draw_weights)
    window = [r['Window'] for r in runs]
    hits = sum(r['hit']>0 for r in window)
    seen = sum(r['seen'] for r in window)
    checks = sum(r['checks'] for r in window)
    anchor = times.sum(axis=0)
    c.update(hits=hits,win=bool(hits>=12 and c['low']>0 and c['save']>=.05),
             skipped=1-seen/(n*checks), checks=checks, seen=seen,
             total=anchor.tolist(), dense=sum(r['dense'] for r in window),
             pairs=sum(r['pairs'] for r in window), ranking=sum(r['sort_ns'] for r in window),
             changed=sum(r['Delay']['hit']!=r['Full']['hit'] for r in runs),
             lost=sum(r['Delay']['hit']==0 and r['Full']['hit']>0 for r in runs))
    return c


def summary(dev,results):
    if not __debug__:
        raise RuntimeError('enable assertion checks')
    freeze(dev)
    indices = weights()
    cells = {}
    for host,file in results.items():
        audit(file,dev)
        for data in s.DATASETS:
            for label in s.CELLS:
                cells[host,data,label] = describe(file,data,label,indices)
    return cells


def tuning(dev):
    curves = sum(row['ns'] for d in s.DATASETS for row in dev[d]['curves'].values())
    grid = {a:sum(sum(row['times'][a]) for d in s.DATASETS for c in dev[d]['cells'].values()
                  for row in c['rows']) for a in s.ARMS[:-1]}
    return {'Curves':curves,**grid}


def load():
    dev = json.loads(s.PILOT.read_bytes())
    records = {k:json.loads((s.HERE/f'{k}.json').read_bytes()) for k in ('m1','linux')}
    return dev,records


def products(name,row):
    d,c = {'har':(568,6),'isolet':(624,26)}[name]
    h = 128
    return row['dense']*d*h + row['seen']*h*c + row['pairs']*d + row['propagated']*h


def tables(dev,records):
    cells = summary(dev,records)
    lines = [
        '# Paired timing evidence',
        '',
        'Each row sums 24 attempts including every miss. Times are milliseconds. '
        'The sorted margin pass, if selected, is inside the clock. '
        'The last arm can skip an eligible first crossing.',
        '',
        '| Host | Data | Order / stride | '+' | '.join(s.ARMS)+' |',
        '|---|---|---|'+'---:|'*len(s.ARMS)]
    for k,c in cells.items():
        lines.append('| '+' | '.join([*k,*[f'{t/1e6:.2f}' for t in c['total']]])+' |')
    lines += ['', '## Versus the fastest measured exact control', '',
              'The lower endpoint is the 0.05/12 paired bootstrap quantile. '
              'Pairs counts seeds that favor Window over the control selected on the entire cell. '
              'A win requires 12 hits, positive lower endpoint and 5% point savings.',
              '', '| Host | Data | Order / stride | Best | Saved | Lower | Pairs | Hits | Win |',
              '|---|---|---|---|---:|---:|---:|---:|---|']
    for k,c in cells.items():
        lines.append('| '+' | '.join(k)+' | {best} | {save:.2%} | {low:.2%} | {paired} | {hits} | {win} |'.format(**c))
    lines += ['', '## Work and delay sensitivity', '',
              'Window rows omitted are relative to scoring every row at every check. '
              'Reorder measures just the sort and permutation in milliseconds. '
              'The extra rows for a ranking pass also count in time and rows. '
              'The last three columns give Window savings relative to Delay, '
              'the number of changed first crossings and the subset lost entirely.',
              '', '| Host | Data | Order / stride | Checks | Rows omitted | Reorder | vs Delay | Changed | Lost |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for k,c in cells.items():
        lines.append('| '+' | '.join(k)+' | {checks} | {skipped:.2%} | {ranking:.2f} | {delay:.2%} | {changed} | {lost} |'.format(
            **dict(c,ranking=c['ranking']/1e6)))
    lines += ['', '## Development cost on M1', '',
              'These totals include all development curves and grid entries, excluding warm-up. '
              'Test timing assumes the policy lock is already available.', '',
              '| Component | Seconds |', '|---|---:|']
    costs = tuning(dev)
    for key,value in [*costs.items(),('Total',sum(costs.values()))]:
        lines.append(f'| {key} | {value/1e9:.4f} |')
    lines += ['', '## Cross-host comparison', '']
    for name in s.DATASETS:
        def trajectory(res):
            return {(row['seed'],row['name']):row['audit'] for row in res[name]['rows']}
        x,y = map(trajectory,records.values())
        assert x.keys()==y.keys()
        diffs = sum(a!=b for key in x for a,b in zip(x[key],y[key],strict=True))
        lines.append(f'* {name} has {diffs:,} differing dense counts across {sum(map(len,x.values())):,} matched checks.')
    lines += ['', '## Exploratory arithmetic diagnostic', '',
              'For each arm, count only the multiplications in validation matrix products. '
              'The fastest exact arm and the least arithmetic may differ. '
              'The final column is Window savings against the latter in multiplications, '
              'with no attempt to translate those counts into seconds. '
              'Peak is the mean of each trajectory’s best observed dense accuracy '
              'at eligible checkpoints across the entire 192-step replay, including after a hit. '
              'It cannot estimate accuracy on unseen data.', '',
              '| Host | Data | Order / stride | Peak | Fewest exact control products | Window (billions) | Products saved |',
              '|---|---|---|---:|---|---:|---:|']
    for host,name,cell in cells:
        rows = [x for x in records[host][name]['rows'] if x['name']==cell]
        peak = np.mean([max(x['audit']) for x in rows])/records[host][name]['n']
        totals = {a:sum(products(name,x['runs'][a]) for x in rows) for a in s.ARMS}
        k = min(EXACT,key=totals.get)
        win = totals['Window']
        lines.append(f'| {host} | {name} | {cell} | {peak:.2%} | {k} | {win/1e9:.3f} | {1-win/totals[k]:.2%} |')
    lines += ['', '## Delay exposure by host', '']
    for host in records:
        selected = [c for k,c in cells.items() if k[0]==host]
        ns = np.array([c['total'] for c in selected]).sum(0)
        changed = sum(c['changed'] for c in selected)
        lines.append(f'* {host} recorded {changed} differences across 144 pairs. '
                     f'Delay used {ns[-1]/1e9:.3f} s and Window used {ns[-2]/1e9:.3f} s in this mix.')
    lines += ['', '## Exploratory tuning payback on M1', '',
              'Assume the fastest exact competitor is already available for free. '
              'Charge Window all its grid runs for this condition. Targets, data and the '
              'attempt mix are fixed and available. Divide this cost by the observed '
              'mean time difference, rounding positive break-even counts up. '
              'These are projections assuming repeated jobs behave like the sample. '
              'They are not new timings or guarantees. No payback is projected for '
              'nonpositive savings. An unsuccessful search ending earlier still saves time.',
              '', '| Data | Order / stride | Window grid (ms) | Mean saved (ms) | Attempts to recover |',
              '|---|---|---:|---:|---:|']
    for (host,name,cell),row in cells.items():
        if host!='m1':
            continue
        rows = dev[name]['cells'][cell]['rows']
        fee = sum(sum(r['times']['Window']) for r in rows)
        gain = min(row['total'][:len(EXACT)])-row['total'][-2]
        count = (fee*len(s.TEST)+gain-1)//gain if gain>0 else 'None'
        lines.append(f'| {name} | {cell} | {fee/1e6:.2f} | {gain/(len(s.TEST)*1e6):.2f} | {count} |')
    lines += ['', '## First-hit sensitivity to cadence', '',
              'Exploratory comparison of the shuffled trajectories. The models see the same '
              'minibatches. Every fourth dense count is identical to the other cadence’s '
              'corresponding count. Each trajectory enters once because both CPUs agreed. '
              'Reversal means a hit immediately followed by failure. The median and maximum '
              'extra training steps are conditional on passing both cadences, including ties. '
              'Changed includes the subset of successes lost entirely.', '',
              '| Data | Hits | Next step observed | Reversals | Changed | Lost | Both passed | Median extra | Maximum extra |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in s.DATASETS:
        comparisons = []
        for host in records.values():
            panel = host[name]
            index = {(v['name'],v['seed']):v for v in panel['rows']}
            sample = []
            for seed in s.TEST:
                one,four = (index[c,seed] for c in ('iid1','iid4'))
                assert one['audit'][3::4]==four['audit']
                first,later = one['runs']['Full']['hit'],four['runs']['Full']['hit']
                assert not later or 0<first<=later
                next_step = 0<first<s.STEPS
                sample.append((first,later,next_step,next_step and one['audit'][first]<panel['goal']))
            comparisons.append(sample)
        assert comparisons[0]==comparisons[1]
        cases = comparisons[0]
        gaps = [b-a for a,b,_,_ in cases if a and b]
        lines.append('| '+' | '.join(map(str,[name,sum(a>0 for a,_,_,_ in cases),
                     sum(v[2] for v in cases),sum(v[3] for v in cases),
                     sum(a!=b for a,b,_,_ in cases),sum(a>0 and b==0 for a,b,_,_ in cases),
                     len(gaps),np.median(gaps),max(gaps)]))+' |')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    print(tables(*load()),end='')
