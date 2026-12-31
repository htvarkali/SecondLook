"""Pilot fitting for the nine timing arms."""
from time import perf_counter_ns as clock
from itertools import combinations
import numpy as np
from engine import search, packed, prepare, update, read, pack, unpack, margins
from network import N, GRID, TASKS
from partition import promote, optimize

OPTIONS = (.025,.065,12.,32.)
PILOTS = 8


def path(task,seed,train,panel,rate):
    begin = clock()
    net,opt,batches = prepare(task,seed,len(train[0]),rate)
    last = clock()
    row = dict(seed=seed,setup=last-begin,params=sum(p.numel() for p in net.parameters()),
               train=[],scores=[],checks=[],errors=[])
    for step,batch in enumerate(batches,1):
        update(net,opt,train,batch)
        if step in GRID:
            t = clock()
            err,logits = read(net,panel,0,N)
            end = clock()
            row["train"].append(t-last)
            row["checks"].append(end-t)
            row["errors"].append(pack(err))
            row["scores"].append(margins(logits,panel[1]).astype("<f4").tobytes().hex())
            last = clock()
    return row,net


def prices(net,panel):
    rng = np.random.default_rng(542711)
    out = {n:[] for n in range(1024,N+1,1024)}
    gather = {n:[] for n in out}
    for rep in range(9):
        ids = rng.permutation(N)
        for size in rng.permutation(list(out)):
            size = int(size)
            start = clock()
            read(net,panel,0,size)
            stop = clock()
            read(net,packed(panel,ids[:size]),0,size)
            end = clock()
            if rep:
                out[size].append(stop-start)
                gather[size].append(end-stop)
    return {k:{str(h):r for h,r in v.items()} for k,v in (("plain",out),("gather",gather))}


def tune(task,train,panel):
    begin = clock()
    base = 530000+100*TASKS.index(task)
    options = []
    for rate in OPTIONS:
        fits = []
        for seed in (base,base+1):
            net,opt,batches = prepare(task,seed,len(train[0]),rate)
            t = clock()
            for b in batches[:120]:
                update(net,opt,train,b)
            duration = clock()-t
            err,_ = read(net,panel,0,N)
            fits.append(dict(ns=duration,correct=N-int(err.sum()),seed=seed))
        options.append(dict(rate=rate,fits=fits))
    rows = []
    for i in range(PILOTS):
        row,net = path(task,base+10+i,train,panel,choose(options))
        rows.append(row)
    data = dict(options=options,rows=rows,prices=prices(net,panel))
    model = fit(data)
    data["development_ns"] = clock()-begin
    return data,model


def choose(options):
    totals = [sum(x["correct"] for x in v["fits"]) for v in options]
    return min((sum(x["ns"] for x in v["fits"]),v["rate"]) for n,v in zip(totals,options)
               if n>=max(totals)-.02*N)[1]


def schedules(accuracy,rows,target):
    """All nonempty subsets. Every miss charges to the update horizon."""
    length = len(GRID)
    mask = np.arange(1,2**length,dtype=np.uint32)[:,None]
    schedule = ((mask>>np.arange(length,dtype=np.uint32))&1).astype(bool)
    elapsed = np.zeros(len(mask),np.int64)
    hits = np.zeros(len(mask),np.int32)
    for y,row in zip(accuracy,rows):
        success = schedule & (y>=target)
        found = success.any(axis=1)
        stop = np.where(found,success.argmax(axis=1),length-1)
        paid = schedule & (np.arange(length)<=stop[:,None])
        elapsed += (np.cumsum(row["train"])[stop]+row["setup"]+
                    (paid*np.asarray(row["checks"])).sum(axis=1))
        hits += found
    ratio = elapsed/np.where(hits,hits,np.nan)
    suffix = np.array([(2**length-2**i)-1 for i in range(length)])
    late = GRID[int(np.nanargmin(ratio[suffix]))]
    best = int(np.nanargmin(ratio))
    return late,[t for t,use in zip(GRID,schedule[best]) if use],float(ratio[best])


def ranks(row,target,start):
    first = GRID.index(start)
    rank = np.frombuffer(bytes.fromhex(row["scores"][first]),"<f4").argsort(kind="stable")
    move = rank
    fixed_r,moving_r,sub = [],[],[]
    for value in row["errors"][first:]:
        err = unpack(value)
        if sub:
            for ids,values in ((rank,fixed_r),(move,moving_r)):
                pos = np.flatnonzero(err[ids])
                values.append(int(pos[N-target])+1 if len(pos)>N-target else N)
            if err.sum()>N-target:
                move = promote(move,err[move],N-target)
        sub.append(err)
        if err.sum()<=N-target:
            break
    return sub,[s[rank] for s in sub[1:]],fixed_r,moving_r


def fit(data):
    rows = data["rows"]
    accuracy = np.array([[N-int(v,16).bit_count() for v in r["errors"]] for r in rows])
    target = int(np.median(accuracy[:,GRID.index(120)]))
    late,schedule,best = schedules(accuracy,rows,target)
    p = {k:{int(n):float(np.mean(v)) for n,v in series.items()} for k,series in data["prices"].items()}
    body,post,fixed,moving,later = [],[],[],[],[]
    for row in rows:
        checks,after,f,m = ranks(row,target,GRID[0])
        body.extend(checks)
        post.extend(after)
        fixed.extend(f)
        moving.extend(m)
        later.extend(ranks(row,target,late)[-1])
    if not post:
        raise ValueError("No post-anchor validation needed on development")
    all_rules = search.fit(np.array(post),np.arange(N),target,p["plain"],712112)
    rules = dict(fixed=optimize(fixed,p["plain"]),move=optimize(moving,p["gather"]),
                 uniform=fit_uniform(np.array(body),target,p["plain"]),
                 single=all_rules["priority_one"],margin=all_rules["priority_multi"])
    rules["late_move"] = optimize(later,p["gather"]) if later else dict(lengths=[],mean_ns=p["plain"][N])
    return dict(rate=choose(data["options"]),target=target,late=late,schedule=schedule,
                schedule_ns=best,params=rows[0]["params"],rules=rules,
                attempts=len(rows),post=len(post),late_post=len(later))


def fit_uniform(bits,target,prices):
    rng = np.random.default_rng(712112)
    perms = [rng.permutation(N) for _ in range(search.REPS)]
    grid = list(range(1024,N,1024))
    ids = np.arange(N)
    masks = search._masks(np.ascontiguousarray(bits.T),perms,ids,ids,N-target,grid,0)
    count = len(bits)*len(perms)
    best = None
    for j in (1,2,3):
        for lengths in combinations(grid,j):
            for spends in search._allocations(j):
                for abandon in ((False,) if j==1 else (False,True)):
                    cost,_ = search._score(lengths,spends,abandon,masks,prices,count)
                    key = (cost,j,lengths,spends,abandon)
                    if best is None or key<best:
                        best = key
    cost,_,lengths,spends,abandon = best
    return dict(census=0,lengths=list(lengths),spends=list(spends),abandon=abandon,predicted_ns=cost/count)
