"""One-shot CPU study. See PROTOCOL.md. Run as a script, once per phase."""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import struct
import sys
from itertools import combinations
from time import perf_counter_ns as clock

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"priority"
sys.path.insert(0, str(PRIOR))
import search
import bet
from study import batches, update, tables, pack, unpack, encode, save, now, digest

N = 12288
TASKS = ("fashion", "kmnist")
ARMS = ("full", "late", "uniform", "votes", "union", "bet", "single", "margin")
GRID = tuple(range(40,177,4))
SEEDS = range(93500,93514)
HASH = {
    "fashion": ("3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
                "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
    "kmnist": ("51467d22d8cc72929e2a028a0428f2086b092bb31cfb79c69cc0a90ce135fde4",
               "e38f9ebcd0f3ebcdec7fc8eabdcdaef93bb0df8ea12bee65224341c8183d8e17")}


def signature():
    files = ["cache/campaign.py","cache/bet.py","cache/BET.md","cache/PROTOCOL.md","priority/study.py","priority/search.py"]
    return dict(files={f:digest((HERE.parent/f).read_bytes()) for f in files},
                python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, threads=torch.get_num_threads(), cpu=platform.machine())


def slot(task, block):
    return 96000+TASKS.index(task)*1000+block*10


def rotation(task):
    rng = np.random.default_rng(92321+TASKS.index(task))
    for _ in range(2):
        perm = rng.permutation(ARMS)
        for shift in rng.permutation(len(ARMS)):
            yield np.roll(perm,shift).tolist()


def data(folder, task, evaluate):
    arrays = []
    for i,f in enumerate(("images-idx3","labels-idx1")):
        raw = (folder/f"train-{f}-ubyte.gz").read_bytes()
        if digest(raw) != HASH[task][i]:
            raise ValueError("Training archive mismatch")
        blob = gzip.decompress(raw)
        header = (2049,60000) if i else (2051,60000,28,28)
        if struct.unpack_from(">"+"I"*len(header),blob) != header:
            raise ValueError("IDX format")
        arrays.append(np.frombuffer(blob,np.uint8,offset=4*len(header)).reshape(60000,-1))
    ids = np.random.default_rng(945910+TASKS.index(task)).permutation(60000)
    train,dev,test = np.split(ids,[60000-2*N,60000-N])
    def get(idx):
        return (torch.from_numpy(arrays[0][idx]).float().div_(255),
                torch.from_numpy(arrays[1][idx,0].copy()).long())
    return get(train), get(test if evaluate else dev)


def make(task,seed):
    torch.manual_seed(seed)
    if task=="fashion":
        model = nn.Sequential(nn.Linear(784,96),nn.ReLU(),nn.Linear(96,10))
    else:
        model = nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    return model,torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=False)


@torch.inference_mode()
def forward(net, panel, i, j):
    x,y = panel
    scores = net(x[i:j])
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Nonfinite score")
    return scores.argmax(1).ne(y[i:j]).numpy(),scores.numpy()


def check(net,panel,budget,spec,limits):
    if spec is None:
        err,z = forward(net,panel,0,N)
        return [err],[z],False,int(err.sum())<=budget
    if spec.get("kind")=="bet":
        prediction, total = limits
        left = seen = 0
        chunks,logits = [],[]
        for right in spec["lengths"]:
            err,z = forward(net,panel,left,right)
            chunks.append(err)
            logits.append(z)
            seen += int(err.sum())
            left = right
            values = bet.wealth(np.concatenate(chunks),prediction[:right],budget,total)
            if values[-1]>=100.000001:
                return chunks,logits,True,False
        err,z = forward(net,panel,left,N)
        chunks.append(err)
        logits.append(z)
        return chunks,logits,False,seen+int(err.sum())<=budget
    a = spec["census"]
    left = seen = 0
    chunks, logits = [],[]
    for right,limit in limits:
        err,z = forward(net,panel,left,right)
        chunks.append(err)
        logits.append(z)
        if not left:
            c = int(err[:a].sum())
        seen += int(err.sum())
        x = seen-c
        left = right
        if c>budget or x>=limit[budget-c]:
            return chunks,logits,True,False
        if spec["abandon"] and x*(N-a) <= min(N-a,budget-c)*(right-a):
            break
    err,z = forward(net,panel,left,N)
    chunks.append(err)
    logits.append(z)
    return chunks,logits,False,seen+int(err.sum())<=budget


def run(task,seed,train,panel,start,target,spec,limits,through=False,keep=False):
    begin = clock()
    net,opt = make(task,seed)
    idx = batches(seed,len(train[0]),GRID[-1])
    first = wall = None
    checks = []
    scores = []
    last = clock()
    setup = last-begin
    for step,batch in enumerate(idx,1):
        update(net,opt,train,batch)
        if step<start or step%4:
            continue
        t = clock()
        parts,z,rejected,success = check(net,panel,N-target,spec,limits)
        end = clock()
        checks.append((step,t-last,end-t,rejected,parts))
        if keep and (success or through):
            scores.append(z)
        if success and first is None:
            first,wall = step,end-begin
            if not through:
                break
        last = end
    return dict(seed=seed,setup_ns=setup,wall_ns=wall or end-begin,
                total_ns=end-begin,hit=first,checks=checks),scores,net


def serialize(row):
    checks = [dict(step=i,train_ns=t,check_ns=u,rejected=b,
                   chunks=[len(p) for p in parts],errors=pack(np.concatenate(parts)))
              for i,t,u,b,parts in row["checks"]]
    return dict(row,checks=checks)


def extract(chunks,labels,ids):
    z = np.concatenate(chunks)
    y = labels.numpy()
    truth = z[np.arange(N),y].copy()
    z[np.arange(N),y] = -np.inf
    result = np.empty(N,dtype=np.float32)
    result[ids] = truth-z.max(1)
    if not np.isfinite(result).all():
        raise ArithmeticError("Invalid margin")
    return result


def ranking(scores):
    # Ascending sums of within-model ranks. Binary inputs are negative error indicators.
    ids = np.arange(N)
    if scores[0].dtype.kind=="f":
        sums = np.zeros(N,dtype=np.int32)
        for score in scores:
            sums[np.lexsort((ids,score))] += ids.astype(np.int32)
    else:
        sums = np.sum(scores,axis=0,dtype=np.int32)
    return np.lexsort((np.random.default_rng(115001).permutation(N),sums))


def order(seed,rank,a):
    perm = np.random.default_rng(seed).permutation(N)
    if a==0:
        return perm
    mask = np.ones(N,bool)
    mask[rank[:a]]=False
    return np.r_[rank[:a],perm[mask[perm]]]


def union_fit(bits,votes,target,tariff):
    # Same length grid, risk allocations and paired permutations as the uniform optimizer.
    a = int(np.any(np.stack(votes)!=0,axis=0).sum())
    grid = [n for n in range(1024,N,1024) if n>a]
    if not grid:
        raise ValueError("No valid history-union read in development")
    rng = np.random.default_rng(89114)
    perms = [rng.permutation(N) for _ in range(32)]
    rank = ranking(votes)
    masks = search._masks(np.ascontiguousarray(bits.T),perms,rank,np.argsort(rank),
                          N-target,grid,a)
    best = None
    size = 32*len(bits)
    for count in (1,2,3):
        for lengths in combinations(grid,count):
            for spends in search._allocations(count):
                for abandon in ((False,) if count==1 else (False,True)):
                    cost,items = search._score(lengths,spends,abandon,masks,tariff,size)
                    key = (cost,count,lengths,spends,abandon,items)
                    if best is None or key<best:
                        best = key
    cost,_,lengths,spends,abandon,items = best
    return dict(census=a,lengths=list(lengths),spends=list(spends),abandon=abandon,
                predicted_ns=cost/size,predicted_images=items/size)


def specialize(arm,rule,cache):
    if arm=="bet":
        return rule,-np.mean(cache,axis=0)
    if arm=="union":
        a = int(np.any(np.stack(cache)!=0,axis=0).sum())
        shift = (a//1024-rule["census"]//1024)*1024
        lengths = [n+shift for n in rule["lengths"] if n+shift<N]
        if not lengths:
            return None,None
        rule = dict(rule,census=a,lengths=lengths,spends=rule["spends"][:len(lengths)])
    return rule,ranking(cache) if rule["census"] else None


def prepare(panel,seed,target,spec,rank=None):
    if spec is None:
        return panel,None,None
    ids = order(seed,rank,spec["census"])
    idx = torch.from_numpy(ids)
    limits = (rank[ids],float(rank.sum())) if spec.get("kind")=="bet" else tables(target,spec)
    return tuple(x.index_select(0,idx) for x in panel),ids,limits


def encode_score(v):
    return dict(dtype=v.dtype.str,hex=v.tobytes().hex())


def trial(task,base,arm,train,panel,plan):
    rules,target = plan["rules"],plan["target"]
    start = plan["late"] if arm=="late" else plan["start"]
    screened = arm not in ("late","full")
    user = arm in ("union","bet") or (arm in ("votes","single","margin") and rules[arm]["census"]>0)
    spec = rules["uniform"] if screened else None
    rows,cache = [],[]
    packing = recovery = sorting = repack = 0
    switched = False
    t = clock()
    if screened:
        layout,ids,limits = prepare(panel,base+430000,target,spec)
        packing = clock()-t
    else:
        layout,ids,limits = panel,None,None
    for j in range(8):
        if j==2 and screened and arm!="uniform":
            candidate = rules[arm]
            if cache or (not user and candidate!=spec):
                begin = clock()
                candidate,rank = specialize(arm,candidate,cache)
                middle = clock()
                layout,ids,limits = prepare(panel,base+540000,target,candidate,rank)
                repack = clock()-middle
                sorting = middle-begin
                switched,spec = True,candidate
        row,outputs,_ = run(task,base+j,train,layout,start,target,spec,limits,
                            through=arm=="full",keep=user and j<2)
        if user and j<2 and row["hit"] is not None:
            begin = clock()
            if arm in ("votes","union","bet"):
                v = np.empty(N,dtype=np.int8)
                v[ids] = -np.concatenate(row["checks"][-1][-1]).astype(np.int8)
            else:
                v = extract(outputs[0],layout[1],ids)
            cache.append(v)
            recovery += clock()-begin
        rows.append(row)
    billed = packing+recovery+sorting+repack+sum(r["wall_ns"] for r in rows)
    return dict(arm=arm,task=task,base=base,packing_ns=packing,extraction_ns=recovery,
                sorting_ns=sorting,repack_ns=repack,elapsed_ns=billed,switched=switched,
                scores=[encode_score(x) for x in cache],rows=[serialize(r) for r in rows],
                load=os.getloadavg(),utc=now())


def warm(task):
    net,opt = make(task,733)
    panel = torch.zeros(256,784),torch.arange(256)%10
    for _ in range(5):
        update(net,opt,panel,torch.arange(128))
    forward(net,panel,0,len(panel[0]))


def dump(path,obj):
    with path.open("xb") as h:
        h.write(gzip.compress((encode(obj)+"\n").encode(),compresslevel=2,mtime=0))
        h.flush()
        os.fsync(h.fileno())


def prices(net,panel):
    rng = np.random.default_rng(611255)
    sizes = range(1024,N+1,1024)
    times = {n:[] for n in sizes}
    for r in range(15):
        for n in rng.permutation(list(sizes)).tolist():
            t = clock()
            int(forward(net,panel,0,n)[0].sum())
            dt = clock()-t
            if r>=3:
                times[n].append(dt)
    return times


def hit(row,target,start):
    return next((q["step"] for q in row["checks"] if q["step"]>=start
                 and N-int(q["errors"],16).bit_count()>=target),None)


def selected(rows,target,start):
    costs,kept = [],[]
    successes = 0
    for r in rows:
        stop = hit(r,target,start)
        successes += stop is not None
        train = r["setup_ns"]
        valid = 0
        for q in r["checks"]:
            train += q["train_ns"]
            if q["step"]>=start:
                kept.append(unpack(q["errors"]))
                valid += q["check_ns"]
                if q["step"]==stop:
                    break
        costs.append((train,valid))
    return successes,costs,kept


def describe(rows,target):
    first = min(h for r in rows if (h:=hit(r,target,40)) is not None)
    start = max(40,first-4)
    anchors = [r for r in rows if hit(r,target,start) is not None][:2]
    core = [r for r in rows if r not in anchors]
    if len(anchors)!=2:
        raise ValueError("Not enough development hits")
    options = []
    for step in GRID:
        if step>=start:
            hits,costs,_ = selected(core,target,step)
            if hits:
                options.append((sum(a+b for a,b in costs)/hits,step))
    return start,min(options)[1],anchors,core


def develop(task,train,panel,out):
    begin = clock()
    raw = []
    for seed in SEEDS:
        row,scores,net = run(task,seed,train,panel,40,N,None,None,through=True,keep=True)
        raw.append((serialize(row),scores))
        print(task,seed,flush=True)
    rows = [r for r,_ in raw]
    target = int(np.median([N-int(r["checks"][GRID.index(120)]["errors"],16).bit_count()
                            for r in rows]))
    start,late,anchors,core = describe(rows,target)
    votes,margins = [],[]
    for r,outputs in raw:
        if r in anchors:
            i = GRID.index(hit(r,target,start))
            votes.append(-unpack(r["checks"][i]["errors"]).astype(np.int8))
            margins.append(extract(outputs[i],panel[1],np.arange(N)))
    tariff = prices(net,panel)
    dump(out/(task+".json.gz"),dict(rows=rows,prices=tariff,
                                  margins=[encode_score(v) for v in margins]))
    means = {n:float(np.mean(v)) for n,v in tariff.items()}
    hits,costs,traces = selected(core,target,start)
    rules = {}
    for name,cache in [("votes",votes),("margin",margins)]:
        fitted = search.fit(np.array(traces),ranking(cache),target,means,89114)
        rules[name] = fitted["priority_multi"]
        if name=="margin":
            rules["single"] = fitted["priority_one"]
            rules["uniform"] = fitted["multi"]
    rules["union"] = union_fit(np.array(traces),votes,target,means)
    rules["bet"] = bet.fit(np.array(traces),-np.mean(votes,axis=0),target,means,89114)
    material = {}
    for arm in ("uniform","votes","margin","single","union","bet"):
        samples = []
        for j in range(4):
            t = clock()
            cache = votes if arm in ("votes","union","bet") else margins
            candidate,group = specialize(arm,rules[arm],cache)
            pre = prepare(panel,693100+j,target,candidate,group)
            samples.append(clock()-t)
        material[arm] = samples
    train_mean = sum(t for t,_ in costs)/len(core)
    q = len(traces)/len(core)
    estimate = {}
    for arm in ARMS:
        if arm=="late":
            h,c,k = selected(core,target,late)
            est = (sum(t for t,_ in c)+len(k)*means[N])/h
        else:
            first = 0 if arm=="full" else float(np.mean(material["uniform"]))
            if arm=="full":
                unit = means[N]
            else:
                unit = (2*rules["uniform"]["predicted_ns"]+6*rules[arm]["predicted_ns"])/8
                if rules[arm]!=rules["uniform"]:
                    first += float(np.mean(material[arm]))
            est = (train_mean+q*unit+first/8)*len(core)/hits
        estimate[arm] = est
    return dict(target=target,start=start,late=late,anchors=[r["seed"] for r in anchors],
                hits=hits,checks=len(traces),rules=rules,material_ns=material,
                predicted_ns=estimate,development_ns=clock()-begin)


def collect(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = args.out
    if folder.exists():
        raise FileExistsError("Keep all data from existing phases")
    plan = {}
    if args.phase=="evaluate":
        if not args.freeze or not args.anchor or digest(args.freeze.read_bytes())!=args.anchor:
            raise RuntimeError("Missing or changed forecast")
        metadata = json.loads(args.freeze.read_bytes())
        if signature()!=metadata["signature"] or any(digest((args.freeze.parent/f).read_bytes())!=v
                                            for f,v in metadata["files"].items()):
            raise RuntimeError("Changed study inputs")
        plan = metadata["tasks"]
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"session.json",dict(signature=signature(),phase=args.phase,anchor=args.anchor,
                                    utc=now(),load=os.getloadavg()))
    inputs = {}
    for task in TASKS:
        warm(task)
        inputs[task] = data(getattr(args,task),task,args.phase=="evaluate")
        if args.phase=="develop":
            plan[task] = develop(task,*inputs[task],folder)
    if args.phase=="evaluate":
        for block in range(16):
            for task in (TASKS if block%2==0 else TASKS[::-1]):
                for arm in list(rotation(task))[block]:
                    key = f"{block:02d}-{task}-{arm}"
                    result = trial(task,slot(task,block),arm,*inputs[task],plan[task])
                    dump(folder/(key+".json.gz"),result)
                    print(key,flush=True)
    inputs = {p.name:digest(p.read_bytes()) for p in sorted(folder.iterdir())}
    path = folder/("freeze.json" if args.phase=="develop" else "complete.json")
    save(path,dict(files=inputs,utc=now(),signature=signature(),tasks=plan if args.phase=="develop" else {}))
    print(digest(path.read_bytes()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["develop","evaluate"])
    p.add_argument("--out",required=True,type=Path)
    for task in TASKS:
        p.add_argument("--"+task,required=True,type=Path)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--anchor")
    collect(p.parse_args())
