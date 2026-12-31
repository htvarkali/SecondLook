"""One stream of twenty campaigns per task and strategy, with paid memoization."""
import argparse
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from design_warm import (HERE, TASKS, SOURCE, FROZEN, REPEATS, N, af, settings, sha,
                         key_digest, indices, split_digest, orders, seed, alias)
import cutoff
import campaign as c
import study


class BoundaryStore:
    """Per-strategy, task-local memoization. No shared cache or prepopulation."""
    def __init__(self, function):
        self.create = function
        self.tables = {}
        self.events = []

    def read(self, M, n, maximum, spending):
        key = tuple(map(int,(M,n,maximum,spending)))
        new = key not in self.tables
        if new:
            self.tables[key] = self.create(*key)
        self.events.append((key,new))
        return self.tables[key]

    def receipt(self):
        events,self.events = self.events,[]
        return [dict(key=list(k), new=new, digest=key_digest(self.tables[k])) for k,new in events]


def sample(folder,task):
    prior_train,_ = c.data(folder,task,False)
    ids = c.torch.from_numpy(indices(task))
    def select(chosen):
        return tuple(v.index_select(0,chosen) for v in prior_train)
    return select(ids[:-N]),select(ids[-N:])


def attempt(stores,task,i,arm,train,panel,plan):
    identity = alias(arm)
    mode = af.underlying(identity)
    init = 0
    if arm in ("full","late"):
        record = c.trial(task,seed(task,i),mode,train,panel,plan)
        events = []
    else:
        begin = perf_counter_ns()
        if (task,arm) not in stores:
            build = c.search.cutoffs if arm in ("legacy","python_uniform") else cutoff.cutoffs
            stores[task,arm] = BoundaryStore(build)
        store = stores[task,arm]
        init = perf_counter_ns()-begin
        with patch.object(study,"cutoffs",store.read):
            record = c.trial(task,seed(task,i),mode,train,panel,plan)
        record["packing_ns"] += init
        record["elapsed_ns"] += init
        events = store.receipt()
    return dict(record,variant=identity,strategy=arm,table_log=events,store_ns=init)


def run(args):
    c.torch.set_num_threads(1)
    c.torch.set_num_interop_threads(1)
    c.torch.use_deterministic_algorithms(True)
    meta = settings()
    if meta["signature"]!=c.signature() or not cutoff.native_available():
        raise RuntimeError("Use the frozen versions and build the native extension")
    binary = Path(os.environ["SECONDLOOK_CUTOFF_LIB"])
    folder = args.out
    folder.mkdir(exist_ok=False,parents=True)
    c.save(folder/"session.json",dict(
        freeze=FROZEN,library=sha(binary),sources={n:sha(HERE.parent/n) for n in SOURCE},
        signature=c.signature(),utc=c.now(),load=os.getloadavg(),
        split={t:split_digest(t) for t in TASKS}))
    inputs = {}
    for t in TASKS:
        c.warm(t)
        inputs[t] = sample(getattr(args,t),t)
    schedule = {t:list(orders(t)) for t in TASKS}
    stores = {}
    for i in range(REPEATS):
        for task in (TASKS if i%2==0 else TASKS[::-1]):
            for arm in schedule[task][i]:
                row = attempt(stores,task,i,arm,*inputs[task],meta["tasks"][task])
                key = f"{i:02d}-{task}-{arm}"
                c.dump(folder/(key+".json.gz"),row)
                print(key,flush=True)
    files = {p.name:sha(p) for p in sorted(folder.iterdir())}
    c.save(folder/"complete.json",dict(utc=c.now(),files=files))
    print(sha(folder/"complete.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for task in TASKS:
        parser.add_argument("--"+task,type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
