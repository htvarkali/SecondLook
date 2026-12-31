"""Post hoc comparison including a shared fixed feature-extraction charge."""
import argparse
from math import ceil
import numpy as np

from segment_report import inputs
from study7 import HERE


def amortize(fixed,base,method,fraction=.03):
    """Minimum positive integer jobs for the desired fractional saving."""
    if min(fixed,base,method)<=0 or not 0<fraction<1:
        raise ValueError('Require positive costs and a fraction strictly between zero and one.')
    excess=(1-fraction)*base-method
    if excess<=0:
        return None
    return max(1,ceil(fraction*fixed/excess))


def summarize():
    costs,rows=inputs()
    for (tag,g),group in rows.items():
        assert len(group)==24 and all(r['hit']>0 for e in group for r in e['runs'].values())
        times={a:np.mean([x['schedule_ns']+x['runs'][a]['ns'] for x in group])/1e6
               for a in group[0]['runs']}
        best=min(('Block','Winner','Envelope','Rank'),key=times.get)
        x,y=times['Segment'],times[best]
        lift=100*(1-x/y)
        cold=costs[tag]
        yield (tag+'-'+g,best,y,x,lift,cold,amortize(cold,y,x))


def report():
    yield '# How much feature reuse would be needed?\n'
    yield ('This descriptive calculation follows the [endpoint experiment](SEGMENTS.md). '
           'All 24 attempts succeeded per method in each setting. Select the fastest observed '
           'exact control separately in each row. Charge both recorded extraction jobs once, '
           'even though that includes development images and duplicated startup. '
           'Let F be this charge, B the mean control time and S the mean Segment time. '
           'For a target fractional saving p, the smallest integer m satisfies '
           'm times ((1 − p)B − S) ≥ pF. A dash means no finite solution. '
           'Assume identical per-job costs in expectation and one shared feature store. '
           'These point estimates omit tuning and storage. They are projections, not timed '
           'deployments, and do not carry the study’s uncertainty guarantee.\n')
    yield 'Recompute with \x60python reuse.py --write\x60. The clock for each job includes training and validation.\n'
    yield '| Setting | Control | Control ms | Segment ms | Head saving % | Extraction s | Jobs for 3% |'
    yield '|---|---|---:|---:|---:|---:|---:|'
    for key,arm,b,x,pt,f,m in summarize():
        yield f"| {key} | {arm} | {b:.3f} | {x:.3f} | {pt:.2f} | {f/1000:.3f} | {m or '—'} |"


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    text='\n'.join(report())+'\n'
    if ap.parse_args().write:
        (HERE/'REUSE.md').write_text(text)
    else:
        print(text,end='')
