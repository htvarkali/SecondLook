"""One-pass timing. Auditing and serialization are outside the charged clock."""
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np
import torch
from network import N, GRID, TASKS, digest, margins, prepare, update, read
from partition import promote
from stats_scale import ARMS, STARTS

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"priority"))
import search
from study import tables, pack, unpack

RANKED = ("single","margin","fixed","move","late_move")
TESTS = ("uniform","single","margin")


def seed(task,i):
    return 520000+100*TASKS.index(task)+i


def rotation(task):
    rng = np.random.default_rng(510031+TASKS.index(task))
    for _ in range(2):
        order = rng.permutation(ARMS)
        for shift in rng.permutation(len(ARMS)):
            yield np.roll(order,shift).tolist()


def checkpoints(plan,arm):
    if arm=="schedule":
        return plan["schedule"]
    if arm in ("late","late_move"):
        return [v for v in GRID if v>=plan["late"]]
    return GRID


def packed(panel,ids):
    index = torch.from_numpy(ids)
    return tuple(tensor.index_select(0,index) for tensor in panel)


def initial(arm,priority,run,rule):
    if arm not in TESTS:
        return priority
    perm = np.random.default_rng(616000+run).permutation(N)
    a = rule["census"]
    if a==0:
        return perm
    mask = np.ones(N,bool)
    mask[priority[:a]] = False
    return np.r_[priority[:a],perm[mask[perm]]]


def build(plan,arm):
    begin = clock()
    limits = tables(plan["target"],plan["rules"][arm])
    return limits,clock()-begin


def charge(cost,i):
    return cost//STARTS+int(i<cost%STARTS)


def inspect(net,panel,ids,arm,rule,bounds,budget):
    """Read incremental chunks. Exact rejections require an observed excess."""
    offset = total = group_errors = 0
    partial = []
    chunks = []
    moving = arm in ("move","late_move")
    for j,end in enumerate(rule["lengths"]):
        if moving:
            out,_ = read(net,packed(panel,ids[offset:end]),0,end-offset)
        else:
            out,_ = read(net,panel,offset,end)
        partial.append(out)
        chunks.append(end-offset)
        offset = end
        total += int(out.sum())
        if bounds is None:
            if total>budget:
                return partial,chunks,True,False
            continue
        a = rule["census"]
        if j==0:
            group_errors = int(out[:a].sum())
        cap = budget-group_errors
        x = total-group_errors
        if cap<0 or x>=bounds[j][1][cap]:
            return partial,chunks,True,False
        if rule["abandon"] and x*(N-a)<=min(N-a,cap)*(end-a):
            break
    if moving:
        out,_ = read(net,packed(panel,ids[offset:]),0,N-offset)
    else:
        out,_ = read(net,panel,offset,N)
    partial.append(out)
    chunks.append(N-offset)
    return partial,chunks,False,total+int(out.sum())<=budget


def trial(task,run,train,panel,arm,plan,limits,share):
    begin = clock()
    net,opt,batches = prepare(task,run,len(train[0]),plan["rate"])
    through = arm=="full"
    steps = checkpoints(plan,arm)
    current = panel
    budget = N-plan["target"]
    rule = plan["rules"].get(arm)
    ids = priority = hit = None
    checks = []
    last = clock()
    setup = last-begin
    sorting = 0
    if arm=="uniform":
        ids = initial(arm,None,run,rule)
        current = packed(panel,ids)
        sorting = clock()-last
        last += sorting
    for step,batch in enumerate(batches,1):
        update(net,opt,train,batch)
        if step not in steps:
            continue
        t = clock()
        original = ids
        if ids is None:
            err,logits = read(net,panel,0,N)
            parts,chunks,reject,passed = [err],[N],False,int(err.sum())<=budget
        else:
            parts,chunks,reject,passed = inspect(net,current,ids,arm,rule,limits,budget)
        end = clock()
        if passed and hit is None:
            hit = step
        if not passed and step!=GRID[-1] and arm in RANKED:
            if ids is None:
                priority = margins(logits,panel[1])
                ids = initial(arm,np.argsort(priority,kind="stable"),run,rule)
                if arm in ("fixed","single","margin"):
                    current = packed(panel,ids)
            elif arm in ("move","late_move"):
                ids = promote(ids,np.concatenate(parts),budget)
        after = clock()
        checks.append((step,t-last,end-t,after-end,reject,chunks,parts,original))
        if passed and not through:
            break
        last = after
    if hit is None and checks[-1][0]!=GRID[-1]:
        # A schedule can end before the horizon. Charge every remaining update.
        tail = clock()-last
    else:
        tail = 0
    return dict(seed=run,hit=hit,setup=setup,share=share,sort=sorting,
                tail=tail,checks=checks,priority=priority)


def compress(group):
    """Lossless delta representation of observed error streams against Full."""
    full = {q[0]:q[-2][0] for q in group["full"]["checks"]}
    margins_by_hash = {}
    rows = {}
    for arm,row in group.items():
        key = None
        if row["priority"] is not None:
            raw = row["priority"].astype("<f4").tobytes()
            key = digest(raw)
            margins_by_hash[key] = raw.hex()
        checks = []
        for step,t,u,v,rejected,chunks,parts,ids in row["checks"]:
            actual = np.concatenate(parts)
            reference = full[step] if ids is None else full[step][ids[:len(actual)]]
            checks.append(dict(step=step,train=t,read=u,reorder=v,reject=rejected,chunks=chunks,
                               flips=np.flatnonzero(actual!=reference).tolist(),
                               digest=digest(np.packbits(actual).tobytes())))
        rows[arm] = dict(row,priority=key,checks=checks)
    return dict(full={str(k):pack(v) for k,v in full.items()},margins=margins_by_hash,rows=rows)
