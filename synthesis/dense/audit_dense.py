"""Verify observed errors, thresholds, witness sets, charges and ordering."""
from hashlib import sha256

import numpy as np

from pilot import GRID, N
import audit_scale as base
from run_dense import ARMS, BASE, STARTS, rotation
from quota import draw, law

require = base.require


def allocation(cost, i):
    return cost//STARTS + int(i < cost % STARTS)


def replay_chunks(old, run, step, limits, expected, flips):
    # Independently reconstruct the shuffled streams and the switch point.
    seed = run*1000+step
    j = 0 if limits is None else draw(limits,seed)
    rng = np.random.default_rng(seed+1)
    inside = rng.permutation(old)
    other = rng.permutation(np.setdiff1d(np.arange(N),old))
    chunks, ids, hits = [], [], []
    cursor = 0
    for phase in range(3):
        pool = inside if phase==1 else other[cursor:]
        while len(pool) and (phase!=0 or len(hits)<j):
            batch,pool = pool[:1024],pool[1024:]
            if phase==0:
                cursor += len(batch)
            chunks.append(len(batch))
            for item in batch:
                error = int(expected[item]) ^ (len(ids) in flips)
                ids.append(item)
                if error:
                    hits.append(item)
            if len(hits)>=len(old):
                return np.array(ids),chunks,np.array(hits[:len(old)])
    return np.array(ids),chunks,None


def extra(row,arm,seed,share,first,plan,reference,margins,limits):
    k = N-plan["target"]+1
    require(row["seed"]==seed and row["share"]==share and not row["tail"],"Start or tail")
    setup = base._clock(row["setup"],True)+share
    order = base._clock(row["sort"])
    ids = old = hit = None
    if arm=="proxy":
        priority = margins[row["priority"]]
        require(np.isfinite(priority).all() and order>0,"Unpaid proxy")
        ids = np.lexsort((np.arange(N),priority))
    else:
        require(row["priority"] is None and not order,"Extra ranking")
    items = flips = train = check = invalid = wrong = caps = transitions = 0
    for i,q in enumerate(row["checks"]):
        step = GRID[i]
        require(step==q["step"] and hit is None,"Wrong step")
        raw = reference[step]
        passing = int(raw.sum())<k
        if arm!="proxy" and i:
            require(old is not None,"No old group")
            if not passing:
                transitions += 1
                caps += int(k-int(raw[old].sum())>128)
            ids,chunks,old = replay_chunks(old,seed,step,limits,raw,set(q["flips"]))
            reject = len(ids)<N
        bits = base._observation(q,raw,ids,False)
        if arm=="proxy":
            chunks,reject = base._decision(bits,ids,arm,plan["rules"][arm],k-1)
        elif not i:
            chunks,reject = [N],False
            old = np.flatnonzero(bits)[:k]
        require(q["chunks"]==chunks and q["reject"]==reject,"Wrong chunks")
        if not reject and int(bits.sum())<k:
            hit = step
            invalid += int(not passing)
        wrong += int(reject and passing)
        flips += len(q["flips"])
        items += len(bits)
        train += base._clock(q["train"],True)
        check += base._clock(q["read"],True)
        order += base._clock(q["reorder"])
    require(hit==row["hit"] and (hit is not None or len(row["checks"])==len(GRID)),"Wrong endpoint")
    return dict(seed=seed,first=first,hit=None if invalid else hit,invalid=invalid,
                wrong=wrong,mismatch=flips,items=items,setup_ns=setup,check_ns=check,
                train_ns=train,order_ns=order,ns=setup+check+train+order,
                outside_cap=caps,transitions=transitions)


def check_group(record,i,plan,prices):
    require(record["index"]==i and record["order"]==list(rotation())[i],"Rotation")
    rows = record["rows"]
    require(set(rows)==set(ARMS) and set(prices)=={*base.TESTS,"quota"} and
            record["prices"]==prices and all(type(v) is int and v>0 for v in prices.values()),"Prices")
    reference = {s:base.ref.bits(record["full"][str(s)]) for s in GRID}
    require(all(len(bits)==N for bits in reference.values()),"Full shape")
    budget = N-plan["target"]
    first = next((s for s in GRID if int(reference[s].sum())<=budget),None)
    margins = {}
    require({r["priority"] for r in rows.values()}-{None}==set(record["margins"]),"Margin set")
    for key,value in record["margins"].items():
        raw = bytes.fromhex(value)
        require(len(raw)==4*N and sha256(raw).hexdigest()==key,"Margin hash")
        margins[key] = np.frombuffer(raw,"<f4")
    limits = law(budget+1,N-budget-1,128)
    out = {}
    for arm,row in rows.items():
        share = allocation(prices.get(arm,0),i)
        if arm in ("quota","old","proxy"):
            out[arm] = extra(row,arm,BASE+i,share,first,plan,reference,margins,
                             limits if arm=="quota" else None)
        else:
            out[arm] = base._row(arm,row,BASE+i,plan,budget,reference,first,share,margins)
    return out
