"""Frozen-feature, class-prototype experiment. See PROTOCOL.md."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = list(range(71201, 71207))
TEST = list(range(72100, 72118))
SETS = ('cifar100', 'tiny')
DEPTHS = (18, 50)
ORDERS = ('mixed', 'burst')
ADDED = 24
MODES = ('Block', 'Winner', 'Envelope')
RULES = MODES + tuple('Late'+name for name in MODES)
WIDTHS = (32, 128, 256)
CUTS = (32, 96, 256)
FLAGS = ['clang++','-std=c++17','-O3','-ffp-contract=off','-mmacosx-version-min=15.0',
         '-dynamiclib','-framework','Accelerate']
_lib = None


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def env():
    return dict(files={n:sha(HERE/n) for n in (
        'features.py','head.cpp','study7.py','PROTOCOL.md')},
        numpy=np.__version__, python=platform.python_version(), platform=platform.platform(),
        flags=FLAGS, compiler=subprocess.check_output(['clang++','--version'], text=True).splitlines()[0])


class Receipt(ct.Structure):
    _fields_ = [(s, ct.c_int64) for s in (
        'initial target hit views skipped columns calls built jumps ns init_ns plan_ns').split()]


def build(path):
    global _lib
    subprocess.run([*FLAGS,str(HERE/'head.cpp'),'-o',str(path)], check=True)
    _lib = ct.CDLL(str(path))
    _lib.evaluate.restype = ct.c_int
    _lib.evaluate.argtypes = [ct.c_void_p]*3+[ct.c_int]*10+[ct.c_void_p,ct.POINTER(Receipt)]


def run(x, v, c, events, gain, first, mode, width, cutoff):
    shots, r = len(x)//c, len(v)//c
    h = len(events)-c
    if (x.shape != (shots*c, x.shape[1]) or v.shape != (r*c, x.shape[1])
            or events.shape != (c+h,) or x.dtype!=np.float32 or v.dtype!=np.float32
            or events.dtype!=np.int32 or not all(a.flags.c_contiguous for a in (x,v,events))):
        raise ValueError('Expected class-major inputs with contiguous storage')
    trace = np.full(h+1, -1, np.int32)
    stats = Receipt()
    result = _lib.evaluate(x.ctypes.data,v.ctypes.data,events.ctypes.data,c,x.shape[1],
                           r,h,shots,gain,first,mode,width,cutoff,trace.ctypes.data,ct.byref(stats))
    if result:
        raise RuntimeError(f'Head engine status {result}')
    return {key:int(getattr(stats,key)) for key,_ in stats._fields_}, trace


def schedule(c, shots, seed, order):
    rng = np.random.default_rng(seed)
    sample = np.stack([rng.permutation(shots)[:ADDED+1]+j*shots for j in range(c)])
    if order == 'burst':
        body = np.concatenate([sample[rng.permutation(c),j:j+8].ravel() for j in (1,9,17)])
    elif order == 'mixed':
        body = rng.permutation(sample[:,1:].ravel())
    else:
        raise ValueError('Unexpected order')
    return np.concatenate([sample[:,0],body]).astype(np.int32)


def inputs(folder, name, depth, dev):
    matrices, stamps = {}, []
    phases = [('develop', ('train','dev') if dev else ('train',))]
    if not dev:
        phases.append(('evaluate', ('test',)))
    c = 100 if name=='cifar100' else 200
    d = 512 if depth==18 else 2048
    for phase, parts in phases:
        with np.load(folder/f'{name}-{depth}-{phase}.npz', allow_pickle=False) as file:
            meta=json.loads(file['meta'].item())
            assert meta['source_sha256']==sha(HERE/'features.py')
            assert (meta['dataset'],meta['depth'],meta['phase'])==(name,depth,phase)
            stamps.append(meta)
            for group in parts:
                x, y = file[group+'_x'], file[group+'_y']
                size = {'train':30,'dev':10,'test':40}[group]
                assert x.shape==(size*c,d) and np.isfinite(x).all()
                assert np.array_equal(y,np.repeat(np.arange(c),size))
                for k,a in [('x',x),('y',y)]:
                    assert hashlib.sha256(a.tobytes()).hexdigest()==meta['groups'][group][k+'_sha256']
                matrices[group]=np.ascontiguousarray(x)
    return c, matrices['train'], matrices['dev' if dev else 'test'], stamps


def crossing(path, target, first=1):
    idx=np.flatnonzero(path[first:]>=target)
    return int(idx[0])+first if len(idx) else -1


def check(r, trace, truth, first):
    got = trace >= 0
    assert np.array_equal(truth[got],trace[got])
    assert r['initial']==truth[0] and r['hit']==crossing(truth,r['target'],first)
    assert r['views']==int(got.sum())-1
    end = len(truth)-1 if r['hit']<0 else r['hit']
    assert r['views']+r['skipped']==end-first+1 and end<=r['built']<len(truth)
    assert 0 < r['init_ns'] <= r['ns'] and 0<=r['plan_ns'] < r['ns']


def gains(paths, n):
    delta = np.array([int(a[-1])-int(a[0]) for a in paths])
    rise = max(1, int(np.floor(.6*np.median(delta))))
    hits = [crossing(a, min(n, int(a[0])+rise)) for a in paths]
    return rise, hits


def select(rows, first):
    """Optimise the dense temporal block first, then the jump cutoffs."""
    plans, estimates = {}, {}
    for family in ('', 'Late'):
        for mode in MODES:
            name=family+mode
            candidates=rows[name]
            means=[sum(r['ns'] for r in option['runs'])/len(DEV) for option in candidates]
            idx=int(np.argmin(means))
            selected=candidates[idx]
            plans[name]=[first if family else 1, MODES.index(mode), selected['width'],selected['cutoff']]
            estimates[name]=means[idx]
    forecasts={}
    for prefix in ('','Late'):
        base=min((prefix+'Block',prefix+'Winner'), key=estimates.get)
        candidate=prefix+'Envelope'
        gain=100*(1-estimates[candidate]/estimates[base])
        forecasts[candidate]=dict(base=base,percent=gain,use=gain>=3)
    return dict(plans=plans,estimates=estimates,forecasts=forecasts)


def pilot(c,x,v,order):
    begin=clock()
    ids=[schedule(c,30,s,order) for s in DEV]
    paths=[run(x,v,c,ev,1,1,3,128,1)[1] for ev in ids]
    gain, hits=gains(paths,len(v))
    late=min((i for i in hits if i>0),default=1)
    rows={name:[] for name in RULES}
    rng=np.random.default_rng(74411)
    def bench(name, width, cut):
        mode=MODES.index(name.removeprefix('Late'))
        first=late if name.startswith('Late') else 1
        runs=[]
        for ev,truth in zip(ids,paths):
            r,t=run(x,v,c,ev,gain,first,mode,width,cut)
            check(r,t,truth,first)
            runs.append(r)
        rows[name].append(dict(width=width,cutoff=cut,runs=runs))
    for f in ('','Late'):
        for w in rng.permutation(WIDTHS):
            bench(f+'Block',int(w),1)
        base=min(rows[f+'Block'], key=lambda a:sum(r['ns'] for r in a['runs']))['width']
        for j in rng.permutation(2*len(CUTS)):
            bench(f+MODES[1+j//len(CUTS)],base,CUTS[j%len(CUTS)])
    choices=select(rows,late)
    return dict(gain=gain,hits=hits,late=late,paths=[a.tolist() for a in paths],
                rows=rows,**choices,pilot_ns=clock()-begin)


def orders():
    rng=np.random.default_rng(71113)
    k=len(RULES)
    assert k%2==0 and len(TEST)%k==0
    rotations=[]
    delta=np.array([(-1)**(i+1)*((i+1)//2) for i in range(k)])
    for _ in range(len(TEST)//k):
        perm=rng.permutation(RULES)
        rotations.extend([perm[(delta+j)%k].tolist() for j in rng.permutation(k)])
    return rotations



def write(file, rec):
    file.write(json.dumps(rec, allow_nan=False, separators=(',',':'))+'\n')
    file.flush()
    os.fsync(file.fileno())


def key(name, depth, order):
    return f'{name}-{depth}-{order}'


def develop(folder, path):
    result=dict(env=env(), inputs={}, cells={})
    for name in SETS:
        for depth in DEPTHS:
            c,x,v,meta=inputs(folder,name,depth,True)
            result['inputs'][f'{name}-{depth}']=meta[0]
            for order in ORDERS:
                label=key(name,depth,order)
                result['cells'][label]=row=pilot(c,x,v,order)
                print(label, row['gain'], row['hits'], row['plans'], flush=True)
    with path.open('x') as out:
        write(out,result)


def evaluate(folder, path, freeze):
    plan=json.loads(freeze.read_text())
    assert plan['env']==env()
    with path.open('x') as out:
        for name in SETS:
            for depth in DEPTHS:
                c,x,v,meta=inputs(folder,name,depth,False)
                assert meta[0]==plan['inputs'][f'{name}-{depth}']
                # Disjoint code warm-up, excluded from the timing comparison.
                run(x,v,c,schedule(c,30,70000,'mixed'),1,1,0,32,1)
                for seed,sequence in zip(TEST,orders(),strict=True):
                    for order in (ORDERS if seed%2 else ORDERS[::-1]):
                        label=key(name,depth,order)
                        policy=plan['cells'][label]
                        gain=policy['gain']*4
                        start=clock()
                        ev=schedule(c,30,seed,order)
                        schedule_ns=clock()-start
                        runs={}
                        traces={}
                        for arm in sequence:
                            runs[arm],traces[arm]=run(x,v,c,ev,gain,*policy['plans'][arm])
                        _,truth=run(x,v,c,ev,gain,1,3,128,1)
                        rec=dict(seed=seed,cell=label,meta=meta[1],freeze=sha(freeze),
                                 schedule_ns=schedule_ns,runs=runs,truth=truth.tolist(),
                                 checked={a:int(np.count_nonzero((trace>=0)&(trace!=truth)))
                                          for a,trace in traces.items()})
                        write(out,rec)
                        for a,r in runs.items():
                            check(r,traces[a],truth,policy['plans'][a][0])
                        print(label,seed,runs['Block']['hit'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['develop','evaluate'])
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--freeze',type=Path)
    args=parser.parse_args()
    if args.out.exists() or not __debug__:
        parser.error('Assertions and a fresh output required')
    with tempfile.TemporaryDirectory() as temp:
        build(Path(temp)/'head.dylib')
        if args.phase=='develop':
            develop(args.data,args.out)
        elif args.freeze:
            evaluate(args.data,args.out,args.freeze)
        else:
            parser.error('Supply a policy freeze')


if __name__=='__main__':
    main()
