"""Reproduce conditional comparisons on the two file-order tasks."""
import json
import argparse
import numpy as np

import recorded as r
import study7 as s
from analysis7 import divide,percent


def analyze():
    indices=np.random.Generator(np.random.PCG64(74277)).integers(24,size=(100000,24))
    cells={(n,g):[] for n in r.SOURCE for g in r.GAINS}
    order=list(r.orders())
    for i,line in enumerate((s.HERE/'archive.jsonl').read_text().splitlines()):
        row=json.loads(line)
        name,gain=row['name'],row['gain']
        pos=(i//2)%24
        bucket=cells[name,gain]
        assert name==list(r.SOURCE)[i//48] and len(bucket)==pos and row['seed']==r.SEEDS[pos]
        assert gain==r.GAINS[(pos+i)%2] and list(row['runs'])==order[pos] and row['schedule_ns']>0
        panel,classes,length=(1200,6,7346) if name=='har' else (1248,26,6212)
        truth=np.array(row['truth'])
        assert truth.shape==(length+1,) and 0<=truth.min()<=truth.max()<=panel
        target=min(panel,gain*panel//100+truth[0])
        for name_arm,x in row['runs'].items():
            assert x['initial']==truth[0]<target==x['target'] and row['checked'][name_arm]==0
            assert s.crossing(truth,target)==x['hit']
            stop=x['hit'] if x['hit']>0 else length
            assert x['views']+x['skipped']==stop and stop<=x['built']<=length
            assert x['columns']>=classes and x['ns']>=x['init_ns']>0 and x['plan_ns']>=0
        bucket.append(row)
    assert all(len(v)==24 for v in cells.values())
    details,contrasts=[],[]
    for (name,gain),group in cells.items():
        key=f'{name}-{gain}'
        times={}
        for arm in r.POLICY:
            receipts=[row['runs'][arm] for row in group]
            ok=np.array([x['hit']>0 for x in receipts])
            t=np.array([row['schedule_ns']+row['runs'][arm]['ns'] for row in group])/1e6
            times[arm]=t
            details.append(dict(key=key,arm=arm,n=ok.sum(),ms=divide(t,ok.sum()),mean=t.mean(),
                                cols=np.mean([x['columns'] for x in receipts]),
                                jumps=np.mean([x['jumps'] for x in receipts]),
                                checks=sum(x['views']+1 for x in receipts)))
        x=times['Segment']
        valid=ok[indices].any(1)
        xx=x[indices].sum(1)
        for arm,y in times.items():
            if arm=='Segment':
                continue
            pct=percent(x,y) if ok.any() else np.nan
            draws=100*(1-xx/y[indices].sum(1))
            lo=np.quantile(np.where(valid,draws,-np.inf),.00125,method='lower')
            hi=np.quantile(np.where(valid,draws,np.inf),.99875,method='higher')
            contrasts.append(dict(key=key,arm=arm,saved=pct,lo=lo,hi=hi,
                                  win=bool(ok.sum()>=20 and lo>0 and pct>=3)))
    return details,contrasts


def report(details,contrasts):
    yield '# File-order results\n'
    yield ('[Prospective plan](RECORDED.md) · [Recorded paths](archive.jsonl) · '
           '[Regenerate](record_report.py) with \x60python record_report.py --write\x60. '
           'Results conditional on fixed panels, record order, hardware and anchor sampling. '
           'Gains 10 and 20 are target increases in percentage points, rounded down in images.\n')
    yield (f"576 attempts. All {sum(d['checks'] for d in details):,} count checks including "
           "initial states matched the cached reference according to the log. All decisions matched. "
           "The file order need not be a deployment chronology.\n")
    yield '## Time saved by Segment\n'
    yield ('Positive savings favor Segment. Intervals are paired 99.75% percentiles. Passing '
           'requires at least 20/24 successes, 3% savings and a positive lower bound.\n')
    yield '| Task | Control | Saved % | Lower % | Upper % | Pass |'
    yield '|---|---|---:|---:|---:|---|'
    for x in contrasts:
        yield '| {key} | {arm} | {saved:.2f} | {lo:.2f} | {hi:.2f} | {win} |'.format(**x)
    yield '\n## All attempts\n'
    yield ('Both times include failures. Columns include initial and speculative work. '
           'Columns and jumps are means per attempt. A dash indicates no successful attempts.\n')
    yield '| Task | Method | Successes | ms/success | ms/attempt | Columns | Jumps |'
    yield '|---|---|---:|---:|---:|---:|---:|'
    for x in details:
        yield ('| {key} | {arm} | {n} | {ms:.3f} | {mean:.3f} | {cols:.1f} | {jumps:.1f} |'
               .format(**x).replace('| inf |','| — |'))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    text='\n'.join(report(*analyze()))+'\n'
    if parser.parse_args().write:
        (s.HERE/'TRANSFER.md').write_text(text)
    else:
        print(text,end='')
