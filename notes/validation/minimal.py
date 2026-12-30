"""Development-only exact certificate audit. Pass the path to pace/results as the first argument.
No training and no model imports. Input consists of dense first hits, a fixed relative
price, and six checkpoint outcomes chosen retrospectively from the fit trajectories.
"""
import json,sys
from pathlib import Path
from fractions import Fraction as F
from itertools import product

folder=Path(sys.argv[1])
specs=json.loads((folder/'freeze.json').read_text())['tasks']
paths=[json.loads(s) for s in (folder/'paths.jsonl').read_text().splitlines()]
# Fit indices are zero-based per task. Values refer only to the check following the first hit.
witness={'letter':{35:[20,23]},'isolet':{55:[9,16],60:[8,52]}}

def audit(task,spec):
    rows=[r for r in paths if r['task']==task and r['split']=='fit']
    hits=[r['hit'] if r['hit'] is not None else 81 for r in rows]
    supported=sorted(set(hits).difference({81})|{0,80})
    a,v=spec['update_ns'],spec['check_ns']
    bits=witness[task]
    assert len(rows)==64 and len(set(hits)-{81})>0
    for t,indices in bits.items():
        assert len(indices)==len(set(indices))==2
        for i in indices:
            assert hits[i]==t and rows[i]['checks'][t//5+1][0]==t+5
            assert rows[i]['checks'][t//5+1][1]<rows[i]['target']
    print(task, 'v/a',float(F(v,a)), 'grid', supported)
    lower=0
    for t,u in zip(supported[1:-1],supported[2:]):
        excess=a*(u-t)*hits.count(t)-v*sum(h>t for h in hits)
        if excess<0:
            # For deletion of t, a single observation can force at most one
            # extra five-step interval and one more validation on a path.
            assert t in bits and u==t+5 and t+10 in supported
            assert excess+5*a+v<0
            lower+=2
            print('  affected',t,'deletion margin',excess,'with one negative at best',excess+5*a+v)
    assert lower==sum(map(len,bits.values()))
    # Everyone succeeds at every unknown point from the first hit on,
    # except the disclosed failures. Simultaneously favorable to every competitor.
    groups={}
    for i,h in enumerate(hits):
        chosen = i in bits.get(h,[])
        forbidden=h+5 if chosen else -1
        key=h,forbidden
        groups[key]=groups.get(key,0)+1

    def cost(schedule):
        total=solves=0
        for (h,skip),size in groups.items():
            for visits,t in enumerate(schedule,1):
                if t>=h and t!=skip:
                    solves+=size
                    break
            total+=size*(t*a+visits*v)
        assert solves==sum(h<81 for h in hits)
        return total

    original=cost(supported)
    diff=None
    ties=0
    for choose in product((0,1),repeat=15):
        schedule=[0]+[5*(i+1) for i,use in enumerate(choose) if use]+[80]
        gap=cost(schedule)-original
        if gap<0:
            raise ValueError((task,schedule,gap))
        if not gap:
            ties+=1
        else:
            diff=gap if diff is None else min(diff,gap)
    print('  minimum witness',lower,'of',sum((80-h)//5 for h in hits if h<=80),
          'ties incl support',ties,'smallest positive total gap',diff)

for task,spec in specs.items():
    audit(task,spec)
