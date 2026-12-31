"""Fresh-seed CPU stress test of a minimum-product validator. See FLOOR.md."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import engine8
import study8 as s

# Only the extended binary interprets this reserved horizon as on-demand mode.
ON_DEMAND = 128
ARMS = (*s.ARMS,'Demand','DemandRank')
SEEDS = range(82300,82324)
LOCK = s.HERE/'floor-lock.json'


def source():
    """Apply an explicit, fail-closed change to the reviewed source in scratch."""
    original = (s.HERE/'net.cpp').read_text()
    digest = json.loads(s.PILOT.read_bytes())['meta']['sources']['net.cpp']
    assert sha256(original.encode()).hexdigest()==digest
    start = '        Vec x, cache(window?n*H:0), gram(window?n*window*B:0);'
    top = '                } else {\n                    double* cross=gram.data()+i*window*B;'
    assert original.count(start)==original.count(top)==1
    # The largest possible cheap lag is strictly smaller than H, since
    # lag*(d+H)<d*H. One tile of temporary storage suffices.
    extended = original.replace(start, f'''        const bool demand=window=={ON_DEMAND};
        Vec x, cache(window?n*H:0), gram(demand?block*H:(window?n*window*B:0));''')
    return extended.replace(top, '''                } else if (demand) {
                    gemm(m,d,lag,rows,train+age[k]*B*d,gram.data(),false,true);
                    gemm(m,lag,H,gram.data(),updates.data()+age[k]*B*H,h,false,false,true);
                    stats[5]+=m*lag;
                    stats[6]+=m*lag;
''' + top)


def build(folder):
    folder = Path(folder)
    (folder/'net.cpp').write_text(source())
    with patch.object(engine8,'HERE',folder):
        return engine8.Engine(folder)


def plan():
    pilot = json.loads(s.PILOT.read_bytes())
    assert s.metadata()['sources']==pilot['meta']['sources']
    specs = {}
    for name in s.DATASETS:
        spec = dict(pct=pilot[name]['pct'],cells={})
        for cell in s.CELLS:
            locked = pilot[name]['cells'][cell]
            grid = locked['policies']
            assert all(cfg[1]!=ON_DEMAND for cfg in grid.values())
            arms = {a:[cfg,1,a=='Dual'] for a,cfg in grid.items()}
            delay = locked['delay_arm']
            arms.update(Delay=[grid[delay],locked['start'],delay=='Dual'],
                        Demand=[[128,ON_DEMAND,0],1,False],
                        DemandRank=[[128,ON_DEMAND,16],1,False])
            assert tuple(arms)==ARMS
            spec['cells'][cell] = arms
        specs[name] = spec
    return dict(seeds=list(SEEDS),data=specs,
                source=sha256(source().encode()).hexdigest(),
                files={f:sha256((s.HERE/f).read_bytes()).hexdigest()
                       for f in ('pilot.json','FLOOR.md','LOCALITY.md','floor8.py')})


def run(engine,panel,spec):
    n = len(panel[3])
    goal = (n*spec['pct']+99)//100
    rows = []
    engine.trial(s.prepare(panel,82999,8),n+1,(128,ON_DEMAND,0))
    for seed in SEEDS:
        for cell in s.scheduled(list(s.CELLS),seed):
            ordered,stride = s.CELLS[cell]
            data = s.prepare(panel,seed,s.STEPS,ordered)
            records = {}
            full_counts = None
            for arm in s.scheduled(ARMS,seed+stride*10000+int(ordered)*1000):
                cfg,start,full = spec['cells'][cell][arm]
                rec,counts,_ = engine.trial(data,goal,cfg,stride,start,full=full)
                records[arm] = rec
                if arm=='Full':
                    full_counts = counts[stride-1::stride].tolist()
            expected = (records['Full']['hit'],records['Full']['correct'])
            for arm,r in records.items():
                if arm!='Delay':
                    s.verify(r,expected)
            rows.append(dict(seed=seed,cell=cell,runs=records,counts=full_counts))
        print('finished',seed,flush=True)
    return dict(goal=goal,n=n,rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['lock','collect'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--data',type=Path)
    args = parser.parse_args()
    if not __debug__ or args.out.exists():
        raise RuntimeError('require assertions and new destination')
    result = plan()
    if args.mode=='collect':
        assert args.data and result==json.loads(LOCK.read_bytes())
        result = dict(lock=sha256(LOCK.read_bytes()).hexdigest(),meta=s.metadata())
        with tempfile.TemporaryDirectory() as temp:
            engine = build(temp)
            for name in s.DATASETS:
                panel = s.load(args.data,name,'test')
                result[name] = run(engine,panel,plan()['data'][name])
    with args.out.open('x') as f:
        json.dump(result,f,separators=(',',':'))
        f.write('\n')


if __name__=='__main__':
    main()
