"""Compile the two extra policies with the immutable first-study engine."""
import argparse
import ctypes as ct
import itertools
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import study7 as s

HERE = s.HERE
ARMS = ('Block','Winner','Envelope','Rank','Segment','LateBlock')
SEEDS = list(range(73100,73124))
STREAMS = ('burst','variable','mixed')


def build(folder):
    source=(HERE/'head.cpp').read_text()
    # Keep all controls, timing boundaries and score kernels unchanged.
    for original,replacement in [
        ('mode>3','mode>5 || (mode>=4 && first!=1)'),
        ('public:',(HERE/'segments.hpp').read_text()+'\npublic:'),
        ('bool use_calendar=', 'if(mode>=4 && segments(target,mode,width,trace)) '
                               '{rec.built=built;return;}\n        bool use_calendar=')]:
        assert source.count(original)==1
        source=source.replace(original,replacement)
    cpp=folder/'combined.cpp'
    cpp.write_text(source)
    lib=folder/'combined.dylib'
    subprocess.run([*s.FLAGS,str(cpp),'-o',str(lib)],check=True)
    s._lib=ct.CDLL(str(lib))
    s._lib.evaluate.restype=ct.c_int
    s._lib.evaluate.argtypes=[ct.c_void_p]*3+[ct.c_int]*10+[ct.c_void_p,ct.POINTER(s.Receipt)]


def schedule(c,seed,stream):
    if stream!='variable':
        return s.schedule(c,30,seed,stream)
    # Same membership as the original streams. Each visit gets a
    # geometric(1/4) number of examples, truncated at exhaustion.
    rng=np.random.default_rng(seed)
    sample=np.stack([rng.permutation(30)[:25]+j*30 for j in range(c)])
    at=np.ones(c,dtype=int)
    seq=[sample[:,0]]
    while np.any(at<25):
        for j in rng.permutation(np.flatnonzero(at<25)):
            end=min(25,at[j]+rng.geometric(.25))
            seq.append(sample[j,at[j]:end])
            at[j]=end
    return np.concatenate(seq).astype(np.int32)


def orders():
    rng=np.random.default_rng(73841)
    delta=np.array([0,1,-1,2,-2,3])
    for _ in range(4):
        labels=rng.permutation(ARMS)
        for offset in rng.permutation(6):
            yield labels[(offset+delta)%6].tolist()


def config(p,tag,stream):
    cell=p['cells'][tag+'-'+('burst' if stream=='variable' else stream)]
    plans={a:cell['plans'][a] for a in ('Block','Winner','Envelope','LateBlock')}
    width=plans['Block'][2]
    plans.update(Rank=[1,4,width,1],Segment=[1,5,width,1])
    return 4*cell['gain'],plans


def run_study(folder,dest):
    p=json.loads((HERE/'pilot.json').read_bytes())
    assert s.env()==p['env']
    first_records={}
    for raw in (HERE/'results.jsonl').read_text().splitlines():
        row=json.loads(raw)
        first_records[row['cell'].rsplit('-',1)[0]]=row['meta']
    permutations=list(itertools.permutations(STREAMS))
    with dest.open('x') as out:
        for name,depth in itertools.product(s.SETS,s.DEPTHS):
            c,x,v,meta=s.inputs(folder,name,depth,False)
            tag=f'{name}-{depth}'
            assert meta==[p['inputs'][tag],first_records[tag]]
            s.run(x,v,c,s.schedule(c,30,70999,'mixed'),1,1,0,32,1)
            for i,(seed,order) in enumerate(zip(SEEDS,orders(),strict=True)):
                for stream in permutations[i%6]:
                    gain,plans=config(p,tag,stream)
                    start=s.clock()
                    events=schedule(c,seed,stream)
                    duration=s.clock()-start
                    runs,traces={},{}
                    for arm in order:
                        runs[arm],traces[arm]=s.run(x,v,c,events,gain,*plans[arm])
                    _,truth=s.run(x,v,c,events,gain,1,3,128,1)
                    changes=1+int(np.sum(np.diff(events[c:]//30)!=0))
                    record=dict(tag=tag,stream=stream,seed=seed,schedule_ns=duration,runs=runs,
                                changes=changes,truth=truth.tolist(),checked={
                                    a:int(np.count_nonzero((tr>=0)&(tr!=truth))) for a,tr in traces.items()})
                    s.write(out,record)
                    for a,r in runs.items():
                        s.check(r,traces[a],truth,plans[a][0])
                print(tag,seed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    if not __debug__ or args.out.exists():
        parser.error('Assertions and fresh output required')
    with tempfile.TemporaryDirectory() as temp:
        build(Path(temp))
        run_study(args.folder,args.out)
