"""Paired campaign comparison and separate archive-to-answer wall clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import numpy as np

import features as f
import segments as m
import study7 as s

SEEDS=list(range(76000,76600))
FOLDS=tuple(m.STREAMS)
PANEL_SEED=75080
ARMS=m.ARMS


def fresh(groups,phase,split=f.stratified):
    assert phase=='develop'
    old=split(groups,phase)
    used=set(old['train']+old['dev'])
    rng=np.random.default_rng(PANEL_SEED)
    selections=[]
    for label,group in enumerate(groups):
        available=[item for item in group if (label,item) not in used]
        assert len(available)==460
        selections.append([(label,available[i]) for i in rng.permutation(len(available))[:70]])
    return {key:[x for rows in selections for x in rows[take]]
            for key,take in [('train',slice(30)),('test',slice(30,None))]}


def encode(name,folder,cache):
    old=f.stratified
    with tempfile.TemporaryDirectory(dir=cache) as work:
        file=Path(work)/'prepared.npz'
        try:
            # Override the split locally only for this synchronous call.
            f.stratified=lambda groups,phase: fresh(groups,phase,old)
            meta=f.extract('develop',name,18,folder/(name+'.bin'),folder,file)
        finally:
            f.stratified=old
        meta.update(phase='campaign',seed=PANEL_SEED)
        c=100 if name=='cifar100' else 200
        with np.load(file,allow_pickle=False) as z:
            x,v=z['train_x'],z['test_x']
            for part,n,a in [('train',30,x),('test',40,v)]:
                assert a.shape==(c*n,512)
                assert np.array_equal(z[part+'_y'],np.repeat(np.arange(c),n))
                assert sha256(a.tobytes()).hexdigest()==meta['groups'][part]['x_sha256']
    return c,x,v,meta


def design():
    # Each of the first 99 squares is wholly within a stream.
    rng=np.random.default_rng(75995)
    blocks=rng.permutation(list(FOLDS)*33).tolist()
    # 600 is not divisible by 18. Final six positions close the three strata.
    for b in range(100):
        perm=rng.permutation(ARMS)
        for j,k in enumerate(rng.permutation(6)):
            order=perm[(k+np.array([0,1,-1,2,-2,3]))%6].tolist()
            yield SEEDS[b*6+j],blocks[b] if b<99 else FOLDS[j%3],order


def measured(c,x,v,seed,g,arm,gain,plan):
    begin=s.clock()
    ev=m.schedule(c,seed,g)
    row,trace=s.run(x,v,c,ev,gain,*plan[arm])
    row['outer_ns']=s.clock()-begin
    return row,trace


def paired(name,folder,out,policy):
    start=s.clock()
    c,x,v,meta=encode(name,folder,out)
    fixed=s.clock()-start
    meta.update(charged_ns=fixed)
    with (out/(name+'-paired.jsonl')).open('x') as stream:
        s.write(stream,meta)
        for seed,g,arms in design():
            gain,plans=m.config(policy,name+'-18',g)
            receipts,traces={},{}
            for arm in arms:
                receipts[arm],traces[arm]=measured(c,x,v,seed,g,arm,gain,plans)
            _,path=s.run(x,v,c,m.schedule(c,seed,g),gain,1,3,128,1)
            end=0
            for a in arms:
                s.check(receipts[a],traces[a],path,plans[a][0])
                end=max(end,receipts[a]['hit'] if receipts[a]['hit']>0 else len(path)-1)
            s.write(stream,dict(seed=seed,g=g,runs=receipts,truth=path[:end+1].tolist(),
                                full_sha256=sha256(path.tobytes()).hexdigest(),checked=True))
            if seed%50==49:
                print(name,'paired',seed,flush=True)
    return meta


def same_decision(row,expected):
    return row.keys()==expected.keys() and all(
        row[k]==expected[k] for k in row if k!='ns' and not k.endswith('_ns'))


def direct(name,folder,out,policy,arm,reference):
    schedule=[(seed,g,*m.config(policy,name+'-18',g)) for seed,g,_ in design()]
    begin=s.clock()
    c,x,v,meta=encode(name,folder,out)
    loaded=s.clock()
    receipts=[measured(c,x,v,seed,g,arm,gain,plans)[0] for seed,g,gain,plans in schedule]
    total=s.clock()-begin
    meta.update(charged_ns=loaded-begin)
    with (out/(name+'-'+arm+'.json')).open('x') as stream:
        s.write(stream,dict(meta=meta,arm=arm,elapsed_ns=total,runs=receipts))
    for part in ('train','test'):
        assert meta['groups'][part]['x_sha256']==reference['groups'][part]['x_sha256']
    paired_rows=(out/(name+'-paired.jsonl')).read_text().splitlines()[1:]
    for row,raw in zip(receipts,paired_rows,strict=True):
        expected=json.loads(raw)['runs'][arm]
        assert same_decision(row,expected)
    print(name,arm,'direct done',flush=True)


def main(folder,out):
    if not __debug__:
        raise ValueError('Assertions required')
    out.mkdir()
    f.torch.set_num_threads(1)
    p=json.loads((s.HERE/'pilot.json').read_bytes())
    assert s.env()==p['env']
    with tempfile.TemporaryDirectory() as temp:
        m.build(Path(temp))
        for name in s.SETS:
            meta=paired(name,folder,out,p)
            for arm in (('Rank','Segment') if name=='cifar100' else ('Segment','Rank')):
                direct(name,folder,out,p,arm,meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    main(args.folder,args.destination)
