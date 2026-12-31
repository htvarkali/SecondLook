"""Dense trials with a shared training loop and fully charged policy changes."""
from time import perf_counter_ns as clock

import numpy as np

from pilot import engine, GRID, N, margins, prepare, proxy, read, update
from partition import promote
from quota import blocks, draw, law
from analysis_dense import ARMS

STARTS = 24
BASE = 870000
REPAIR = ("old","quota")


def rotation():
    rng = np.random.default_rng(874012)
    for _ in range(2):
        base = rng.permutation(ARMS)
        for shift in rng.permutation(len(base)):
            yield np.roll(base,shift).tolist()


def setup(plan):
    tables, prices = {}, {}
    for arm in engine.TESTS:
        tables[arm],prices[arm] = engine.build(plan,arm)
    k = N-plan["target"]+1
    t = clock()
    tables["quota"] = law(k,N-k,128)
    prices["quota"] = clock()-t
    return tables,prices


def repair(net,panel,old,seed,limits):
    j = 0 if limits is None else draw(limits,seed)
    gen = blocks(old,N,j,seed+1)
    ids, parts = [], []
    block = next(gen)
    while True:
        ids.append(block)
        bits,_ = read(net,engine.packed(panel,block),0,len(block))
        parts.append(bits)
        try:
            block = gen.send(bits)
        except StopIteration as stop:
            witnesses = stop.value
            break
    order = np.concatenate(ids)
    chunks = list(map(len,parts))
    reject = len(order)<N
    passed = witnesses is None
    if reject and passed:
        raise ValueError("Incomplete pass")
    return (parts,chunks,reject,passed),order,witnesses


def trial(run,train,panel,arm,plan,limits,share):
    begin = clock()
    net,opt,batches = prepare(run,len(train[0]),plan["rate"])
    steps = engine.checkpoints(plan,arm)
    current = panel
    budget = N-plan["target"]
    rule = plan["rules"].get(arm)
    ids = priority = hit = old = None
    checks = []
    last = clock()
    setup_time = last-begin
    sorting = 0
    if arm in ("uniform","proxy"):
        if arm=="proxy":
            priority = proxy(run,train,panel)
            ids = priority.argsort(kind="stable")
        else:
            ids = engine.initial(arm,None,run,rule)
        current = engine.packed(panel,ids)
        sorting = clock()-last
        last += sorting
    for step,batch in enumerate(batches,1):
        update(net,opt,train,batch)
        if step not in steps:
            continue
        t = clock()
        original = ids
        if old is not None:
            result,original,old = repair(net,panel,old,run*1000+step,limits)
            parts,chunks,reject,passed = result
        elif ids is None:
            err,logits = read(net,panel,0,N)
            parts,chunks,reject,passed = [err],[N],False,int(err.sum())<=budget
        else:
            parts,chunks,reject,passed = engine.inspect(net,current,ids,arm,rule,limits,budget)
        end = clock()
        if passed and hit is None:
            hit = step
        if not passed and step!=GRID[-1]:
            if arm in engine.RANKED and ids is None:
                priority = margins(logits,panel[1])
                ids = engine.initial(arm,np.argsort(priority,kind="stable"),run,rule)
                if arm in ("fixed","single","margin"):
                    current = engine.packed(panel,ids)
            elif arm in ("move","late_move"):
                ids = promote(ids,np.concatenate(parts),budget)
            elif arm in REPAIR and original is None:
                old = np.flatnonzero(parts[0])[:budget+1]
        after = clock()
        checks.append((step,t-last,end-t,after-end,reject,chunks,parts,original))
        if passed and arm!="full":
            break
        last = after
    tail = clock()-last if hit is None and checks[-1][0]!=GRID[-1] else 0
    return dict(seed=run,hit=hit,setup=setup_time,share=share,sort=sorting,
                tail=tail,checks=checks,priority=priority)
