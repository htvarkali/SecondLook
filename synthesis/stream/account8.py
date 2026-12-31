"""Post hoc arithmetic audit, holding the recorded per-check demands fixed."""
import json
from collections import defaultdict
import numpy as np

import report8 as report
import study8 as study


def windows(values, width):
    padded = np.pad(values,(width-1,width-1))
    return np.lib.stride_tricks.sliding_window_view(padded, width)


def floor_price(counts, rebuild, step):
    """Minimum hidden-layer products, including the clipped final windows."""
    if not counts or min(counts)<0 or min(rebuild,step)<=0:
        raise ValueError('nonnegative counts and positive prices required')
    k,r = divmod(rebuild,step)
    if k==0:
        return rebuild*sum(counts)
    short = int(windows(counts,k).max(axis=1).sum())
    long = int(windows(counts,k+1).max(axis=1).sum())
    return (step-r)*short + r*long


def trace(counts,n,d,classes,stride,config,full):
    """Independently count cache events, including wasted prefetched dot products."""
    block,horizon,rank = config
    block = block or n
    tiles = (n+block-1)//block
    last = [0]*tiles
    first = [0]*tiles
    rebuild = d*128
    step = 8*(d+128)
    dense = pairs = propagated = ideal = resets = 0
    for j,size in enumerate(counts,1):
        if not 0<=size<=n or (size<n and size%block):
            raise ValueError('incomplete tile')
        if not size:
            continue
        t = j*stride
        assert not (full or t==rank) or size==n
        for tile,begin in enumerate(range(0,size,block)):
            m = min(n-begin,block)
            gap = t-last[tile]
            base = min(rebuild,gap*step) if last[tile] else rebuild
            ideal += m*base
            if not last[tile] or gap>horizon or gap*step>=rebuild:
                dense += m
                resets += m*(rebuild-base)
            else:
                if not first[tile] or t>first[tile]+horizon:
                    first[tile] = last[tile]
                    pairs += m*8*min(horizon,study.STEPS-first[tile])
                propagated += 8*m*gap
            last[tile] = t
        if t==rank:
            first = [0]*tiles
    optimum = floor_price(counts,rebuild,step*stride)
    assert ideal==optimum
    assert dense*rebuild + propagated*(d+128)==optimum+resets
    purchases = dict(seen=sum(counts),dense=dense,pairs=pairs,propagated=propagated)
    account = dict(minimum=optimum+128*classes*sum(counts),
                   resets=resets,unused=d*(pairs-propagated))
    return purchases,account


def audit(demands,pilot,host):
    draws = defaultdict(lambda: defaultdict(int))
    attempts = 0
    for name,d,c in [('har',568,6),('isolet',624,26)]:
        panel = host[name]
        for row in panel['rows']:
            cell = row['name']
            counts = demands[name][cell][str(row['seed'])]
            assert counts.keys()==row['runs'].keys()
            policies = pilot[name]['cells'][cell]
            stride = study.CELLS[cell][1]
            for arm,rec in row['runs'].items():
                visited = counts[arm]
                key = arm if arm!='Delay' else policies['delay_arm']
                cfg = policies['policies'][key]
                assert len(visited)==(rec['hit'] or study.STEPS)//stride
                assert sum(v>0 for v in visited)==rec['checks']
                numbers,parts = trace(visited,panel['n'],d,c,stride,cfg,
                                      key in ('Full','Eager','Dual'))
                for field,num in numbers.items():
                    assert num==rec[field],(name,row['seed'],cell,arm,field,num,rec[field])
                total = report.products(name,rec)
                assert min(parts.values())>=0 and sum(parts.values())==total
                combined = draws[name,cell,arm]
                for field,num in parts.items():
                    combined[field] += num
                combined['actual'] += total
                attempts += 1
    assert attempts==1008
    return dict(draws)


def tables(demand_file):
    if not __debug__:
        raise RuntimeError('enable assertions')
    pilot,hosts = report.load()
    requests = json.loads(demand_file.read_bytes())
    a,b = [audit(requests,pilot,host) for host in hosts.values()]
    assert a==b
    lines = [
        '# Lower bound and actual validation work', '',
        'Post hoc reconstruction of the published runs, with no new timing measurements. '
        'Each row totals 24 attempts. Both hosts had the same product counts. '
        'For its own fixed sequence of row counts each arm has a different minimum. '
        'All entries are billions of scalar multiplications in matrix products. '
        'Excess is relative to that arm’s minimum.', '',
        'A reset rebuilds a tile when propagating its missing updates could use fewer products. '
        'Unused products are cross-products bought but never applied. '
        'A full check at a sort boundary prevents any additional penalty for changing the order, '
        'conditional on the row counts. The full check itself still costs work. '
        'No gradient, sorting, packing or synchronization cost enters this diagnostic. '
        'Direct arithmetic, cache reuse and the two excess terms are checked as integers before rounding.',
        '', '| Data | Order / stride | Arm | Minimum | Reset excess | Unused | Actual | Excess |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for data,cell,arm in sorted(a):
        row = a[data,cell,arm]
        totals = ' | '.join(f"{row[f]/1e9:.4f}" for f in ['minimum','resets','unused','actual'])
        extra = row['actual']/row['minimum']-1
        lines.append(f'| {data} | {cell} | {arm} | {totals} | {extra:.2%} |')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    print(tables(study.HERE/'demand8.json'),end='')
