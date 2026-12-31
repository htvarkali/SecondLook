"""Out-of-domain check on original UCI row order. See RECORDED.md."""
import argparse
from collections import OrderedDict
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
import segments as m
import study7 as s

SOURCE = {
    'har':'c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031',
    'isolet':'fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053'
}
POLICY = OrderedDict(Block=(0,128),Narrow=(0,32),Winner=(1,128),
                     Envelope=(2,128),Rank=(4,128),Segment=(5,128))
SEEDS = list(range(74300,74324))
GAINS = (10,20)


def build(folder):
    # Change only the per-class sample guard for these longer recordings.
    original = m.HERE
    source = (original/'head.cpp').read_text()
    assert source.count('shots>64')==1
    (folder/'head.cpp').write_text(source.replace('shots>64','shots>2048'))
    try:
        (folder/'segments.hpp').write_bytes((original/'segments.hpp').read_bytes())
        m.HERE = folder
        m.build(folder)
    finally:
        m.HERE = original


def source(path,name):
    assert s.sha(path)==SOURCE[name]
    with zipfile.ZipFile(path) as z:
        if name=='har':
            with zipfile.ZipFile(io.BytesIO(z.read('UCI HAR Dataset.zip'))) as rows:
                for part in ('train','test'):
                    def load(letter):
                        file=f'UCI HAR Dataset/{part}/{letter}_{part}.txt'
                        return np.loadtxt(io.BytesIO(rows.read(file)),dtype=np.float32)
                    yield load('X'),load('y').astype(int)-1
        else:
            for member in ('isolet1+2+3+4.data.Z','isolet5.data.Z'):
                raw=subprocess.check_output(['gzip','-dc'],input=z.read(member))
                data=np.loadtxt(io.BytesIO(raw),delimiter=',',dtype=np.float32)
                yield data[:,:-1],data[:,-1].astype(int)-1


def layout(name,train,test):
    c,r,dim={'har':(6,200,561),'isolet':(26,48,617)}[name]
    x,y=train
    v,z=test
    assert set(y)==set(z)==set(range(c)) and x.shape==(len(y),dim) and v.shape==(len(z),dim)
    assert np.isfinite(x).all() and np.isfinite(v).all()
    # Class-major, zero padded to allow storing all stream examples. Padding is never used.
    shots=int(np.bincount(y).max())
    assert 1<shots<=2048
    features=np.zeros((shots*c,dim),np.float32)
    events=np.empty(len(y),np.int32)
    choices=[]
    per_class=[]
    for j in range(c):
        at=np.flatnonzero(y==j)
        assert len(at)>1
        where=j*shots+np.arange(len(at))
        features[where]=x[at]
        events[at]=where
        choices.append(at)
        per_class.append(v[np.flatnonzero(z==j)[:r]])
    panel=np.ascontiguousarray(np.concatenate(per_class),np.float32)
    assert len(panel)==c*r and np.array_equal(events//shots,y)
    return c,features,panel,events,choices


def schedule(seed,events,choices):
    rng=np.random.default_rng(seed)
    picks=np.array([rng.choice(at) for at in choices])
    return np.concatenate([events[picks],np.delete(events,picks)])


def orders():
    rng=np.random.default_rng(74911)
    for _ in range(4):
        labels=rng.permutation(list(POLICY))
        for offset in rng.permutation(6):
            yield labels[(offset+np.array([0,1,-1,2,-2,3]))%6].tolist()


def study(archives,output):
    with output.open('x') as f:
        for name in SOURCE:
            c,x,v,events,choices=layout(name,*source(archives/(name+'.zip'),name))
            shots=len(x)//c
            s.run(x,v,c,schedule(74199,events,choices),1,1,0,32,1)
            for seed,arms in zip(SEEDS,orders(),strict=True):
                for gain in (GAINS if seed%2==0 else GAINS[::-1]):
                    start=s.clock()
                    ids=schedule(seed,events,choices)
                    duration=s.clock()-start
                    target=gain*len(v)//100
                    runs,traces={},{}
                    for a in arms:
                        mode,width=POLICY[a]
                        runs[a],traces[a]=s.run(x,v,c,ids,target,1,mode,width,32)
                    _,truth=s.run(x,v,c,ids,target,1,3,128,1)
                    s.write(f,dict(name=name,seed=seed,gain=gain,schedule_ns=duration,
                                   changes=1+int(np.sum(np.diff(ids[c:]//shots)!=0)),
                                   runs=runs,truth=truth.tolist(),checked={a:int(np.count_nonzero(
                                       (t>=0)&(t!=truth))) for a,t in traces.items()}))
                    for a in arms:
                        s.check(runs[a],traces[a],truth,1)
                print(name,seed,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archives',type=Path)
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    if args.dest.exists() or not __debug__:
        ap.error('Fresh output and assertions required')
    with tempfile.TemporaryDirectory() as temp:
        build(Path(temp))
        study(args.archives,args.dest)
