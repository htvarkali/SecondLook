"""Frozen policy grids, paired collection and log transport. See PROTOCOL.md."""
import argparse
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import numpy as np

from engine8 import Engine, HERE, prepare
from panel8 import load

STEPS = 192
DEV = range(81100,81105)
TEST = range(81200,81224)
DATASETS = ('har','isolet')
CELLS = {'iid1':(False,1), 'iid4':(False,4), 'file1':(True,1)}
ARMS = ('Full','Cut','Eager','Dual','Immediate','Window','Delay')
PILOT = HERE/'pilot.json'


def grid(stride):
    # Tuples denote tile rows (0 = whole), Gram horizon and ranking step.
    tiles = (128,512)
    windows = (8,32)
    return dict(
        Full=[(0,0,0)],
        Cut=[(b,0,r) for b in tiles for r in (0,16)],
        Eager=[(0,stride,0)],
        Dual=[(b,w,0) for b in (0,*tiles) for w in windows],
        Immediate=[(b,stride,r) for b in tiles for r in (0,16)],
        Window=[(b,w,r) for b in tiles for w in windows for r in (0,16)])


def scheduled(items, seed):
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[j] for j in order]


def crossing(counts, goal):
    hits = np.flatnonzero(counts>=goal)
    return (int(hits[0]+1),int(counts[hits[0]])) if hits.size else (0,0)


def verify(rec, expected):
    if (rec['hit'],rec['correct']) != expected:
        raise RuntimeError('decision mismatch')


def lock(grid_by_arm, rows):
    cost = {(arm,i):sum(row['times'][arm][i] for row in rows)
            for arm,choices in grid_by_arm.items() for i in range(len(choices))}
    selected = {a:min(range(len(g)),key=lambda i:cost[a,i]) for a,g in grid_by_arm.items()}
    choices = {a:list(grid_by_arm[a][i]) for a,i in selected.items()}
    best = min(selected, key=lambda a:cost[a,selected[a]])
    typical = sorted(row['hit'] or STEPS for row in rows)[len(rows)//2]
    return dict(policies=choices, delay_arm=best, start=max(1,typical//2))


def pilot(engine, panel):
    n = len(panel[3])
    curves = {}
    for seed in DEV:
        data = prepare(panel,seed,STEPS)
        rec, counts, _ = engine.trial(data,n+1,(0,0,0))
        curves[seed] = dict(counts=counts.tolist(),ns=rec['ns'])
    peak = sorted(max(r['counts']) for r in curves.values())[len(curves)//2]
    pct = max(1,96*peak//n)
    goal = (pct*n+99)//100
    cells = {}
    for name,(ordered,stride) in CELLS.items():
        options = grid(stride)
        jobs = [(a,i,g) for a,gs in options.items() for i,g in enumerate(gs)]
        rows = []
        for seed in DEV:
            data = prepare(panel,seed,STEPS,ordered)
            times = {a:[None]*len(gs) for a,gs in options.items()}
            expected = set()
            for a,i,g in scheduled(jobs,seed+stride*10000):
                rec,_,_ = engine.trial(data,goal,g,stride,full=a=='Dual')
                times[a][i] = rec['ns']
                expected.add((rec['hit'],rec['correct']))
            (hit,correct), = expected
            if not ordered:
                assert crossing(np.array(curves[seed]['counts'])[stride-1::stride],goal)[0]*stride == hit
            rows.append(dict(seed=seed,times=times,hit=hit,correct=correct))
        cells[name] = dict(rows=rows,**lock(options,rows))
        print('locked',name,pct,cells[name]['policies'],flush=True)
    return dict(pct=pct,n=n,curves=curves,cells=cells)


def evaluate(engine, panel, pilot):
    n = len(panel[3])
    goal = (pilot['pct']*n+99)//100
    rows = []
    for seed in TEST:
        for name in scheduled(list(CELLS),seed):
            ordered,stride = CELLS[name]
            data = prepare(panel,seed,STEPS,ordered)
            policy = pilot['cells'][name]
            runs = {}
            for arm in scheduled(ARMS,seed+stride*10000+int(ordered)*1000):
                key = policy['delay_arm'] if arm=='Delay' else arm
                config = policy['policies'][key]
                start = policy['start'] if arm=='Delay' else 1
                rec,counts,_ = engine.trial(data,goal,config,stride,start,full=key=='Dual')
                runs[arm] = rec
                if arm=='Full':
                    expected = crossing(counts,goal)
            for arm,rec in runs.items():
                if arm!='Delay':
                    verify(rec,expected)
            rows.append(dict(seed=seed,name=name,runs=runs))
        print('completed seed',seed,flush=True)
    # Keep the longer untimed dense audits outside all paired blocks.
    for row in rows:
        ordered,stride = CELLS[row['name']]
        data = prepare(panel,row['seed'],STEPS,ordered)
        _,scores,_ = engine.trial(data,n+1,(0,0,0),stride)
        row['audit'] = scores[stride-1::stride].tolist()
        for arm,rec in row['runs'].items():
            first = pilot['cells'][row['name']]['start'] if arm=='Delay' else 1
            series = scores.copy()
            series[:first-1] = -1
            verify(rec,crossing(series,goal))
    return dict(n=n,goal=goal,rows=rows)


def emit(raw):
    print('STREAM8_SHA',sha256(raw).hexdigest())
    text = base64.b64encode(gzip.compress(raw,mtime=0)).decode()
    for i in range(0,len(text),2000):
        print('STREAM8_PART',i,text[i:i+2000])


def restore(text):
    parts = {}
    digest = None
    for line in text.splitlines():
        if 'STREAM8_SHA ' in line:
            digest = line.split('STREAM8_SHA ')[1].strip()
        if 'STREAM8_PART ' in line:
            offset, data = line.split('STREAM8_PART ')[1].split()
            parts[int(offset)] = data
    raw = gzip.decompress(base64.b64decode(''.join(parts[i] for i in sorted(parts)),validate=True))
    if sha256(raw).hexdigest()!=digest:
        raise ValueError('transport digest mismatch')
    return raw


def metadata():
    cmd = ['sysctl','-n','machdep.cpu.brand_string'] if sys.platform=='darwin' else ['lscpu']
    lines = subprocess.check_output(cmd,text=True).splitlines()
    cpu = lines[0] if len(lines)==1 else next(row.split(':',1)[1].strip()
                                               for row in lines if row.startswith('Model name:'))
    return dict(cpu=cpu,system=sys.platform,machine=platform.machine(),python=platform.python_version(),
                numpy=np.__version__,compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
                sources={f:sha256((HERE/f).read_bytes()).hexdigest() for f in
                         ['engine8.py','study8.py','net.cpp','panel8.py','PROTOCOL.md']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['pilot','test','ci','restore'])
    parser.add_argument('path',type=Path)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions required')
    if args.mode=='restore':
        raw = restore(args.path.read_text())
    else:
        dev = args.mode=='pilot'
        meta = metadata()
        if not dev:
            frozen = json.loads(PILOT.read_bytes())
            assert frozen['meta']['sources']==meta['sources']
            meta['pilot'] = sha256(PILOT.read_bytes()).hexdigest()
        result = {'meta':meta}
        with tempfile.TemporaryDirectory() as folder:
            engine = Engine(folder)
            for name in DATASETS:
                panel = load(args.path,name,'dev' if dev else 'test')
                # Independent, disjoint warm-up for the same shapes.
                engine.trial(prepare(panel,81999,8), len(panel[3])+1,(0,8,0))
                result[name] = pilot(engine,panel) if dev else evaluate(engine,panel,frozen[name])
        raw = (json.dumps(result,separators=(',',':'))+'\n').encode()
    if args.mode=='ci':
        emit(raw)
    else:
        if not args.out:
            raise ValueError('--out required')
        with args.out.open('xb') as target:
            target.write(raw)


if __name__=='__main__':
    main()
