"""Separate development, lock checks, timed deployment and offline evidence replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns as tick

import numpy as np
import sklearn
import torch

import study as original
from diagnostics.policies import evaluate
from frontiers.comparisons import fit
from .data import panels, ARCHIVES
from .runtime import Runtime
from .training import ARMS, TASKS, seed_of, attempt

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
N = 64
FIT = {"fit":128, "tune":64}
SEED = 749101


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n"


def store(path, text):
    with path.open("x") as f:
        f.write(text)


def goal(name):
    return json.loads((ROOT/"pilot.json").read_text())[name]["target"]/520


def order():
    rng = np.random.default_rng(SEED)
    for i in range(N):
        for name in rng.permutation(TASKS).tolist():
            for j,arm in enumerate(rng.permutation(ARMS).tolist()):
                yield name,i,j,arm


def records(folder, test=False):
    path = folder/("reference.jsonl" if test else "development.jsonl")
    counts = {"test":N} if test else FIT
    groups = {(k,s):[] for k in TASKS for s in counts}
    goals = {n:goal(n) for n in TASKS}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        k,s = r["cell"],r["split"]
        rows = groups[k,s]
        hit = next((5*i for i,a in enumerate(r["accuracy"]) if a>=goals[k]),None)
        require(r["seed"]==seed_of(k,s,len(rows)) and r["index"]==len(rows)
                and r["target"]==goals[k] and r["hit"]==hit and r["stop"]==(80 if hit is None else hit)
                and len(r["accuracy"])==r["stop"]//5+1 and all(0<=a<=1 for a in r["accuracy"])
                and r["elapsed_ns"]>0 and (r["secondary"] is not None)==(test and hit is not None),
                "Bad trajectory or cohort")
        rows.append(r)
    require(all(len(rows)==counts[s] for (_,s),rows in groups.items()),"Wrong record count")
    return groups


def source_hashes():
    """Bind the project code, including imported training, decisions and feature extraction."""
    repo = ROOT.parent
    paths = [ROOT/"PROTOCOL.md", ROOT/"pilot.json", repo/"requirements.txt",
             repo/"extensions"/"requirements.txt"]
    for package in ("impact", "extensions", "diagnostics", "frontiers"):
        paths.extend((repo/package).rglob("*.py"))
    return {p.relative_to(repo).as_posix(): original.digest(p) for p in sorted(paths)}


def reconstruct(folder):
    data = records(folder)
    policies, setup, choices = {}, {}, {}
    for name in TASKS:
        start = tick()
        b = fit(data[name,"fit"],data[name,"tune"],trees=128,seed=0)
        fit_ns = tick()-start
        p = b.primary
        runtime = Runtime(b)
        policies[name] = b,runtime
        setup[name] = dict(development_ns=sum(r["elapsed_ns"] for s in FIT for r in data[name,s]),
                           fit_ns=fit_ns,compile_ns=runtime.compile_ns,filter_ns=runtime.filter_ns)
        choices[name] = dict(policy=p.spec(),base=original.spec(p.base),
                             delay=original.tree_digest(p.delay) if p.delay else None,
                             control=original.tree_digest(b.control.base.models["TimeRich"])
                             if p.price is not None else None)
    lock = dict(sources=source_hashes(),inputs=ARCHIVES,
                rows=original.digest(folder/"development.jsonl"),choices=choices,
                seeds=SEED,n=N,order=sha256(encode(list(order())).encode()).hexdigest(),
                cpu=platform.machine(),system=platform.system(),python=platform.python_version(),
                numpy=np.__version__,sklearn=sklearn.__version__,torch=str(torch.__version__),
                threads=torch.get_num_threads())
    return policies,lock,setup


def develop(root,folder=OUT):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"development.jsonl").open("x") as f:
        for name in TASKS:
            data = panels(name,root)
            target = goal(name)
            attempt(name,data,"warm",1,target)
            for split,n in FIT.items():
                for i in range(n):
                    f.write(encode(attempt(name,data,split,i,target)))
                    f.flush()
    _,lock,setup = reconstruct(folder)
    store(folder/"setup.json",encode(setup))
    lock["setup"] = original.digest(folder/"setup.json")
    store(folder/"lock.json",json.dumps(lock,sort_keys=True,indent=2,allow_nan=False)+"\n")


def verify(folder=OUT):
    policies,lock,_ = reconstruct(folder)
    lock["setup"] = original.digest(folder/"setup.json")
    require(lock==json.loads((folder/"lock.json").read_text()),"Development or policy changed")
    return policies


def reference_actions(b, rows):
    _, primary = evaluate(b.primary,rows)
    _, control = evaluate(b.control,[dict(r,extra=r["control"]) for r in rows])
    d = {(a["seed"],a["method"]):a for a in primary}
    for a in control:
        if a["method"]=="Selective":
            d[a["seed"],"Control"] = a
    return d


def audit(row, ref, expected, runtime):
    """Check a real stop against an independent full-trajectory sklearn replay."""
    arm = row["arm"]
    seed = ref["seed"]
    require(seed==row["seed"] and ref["index"]==row["index"] and ref["cell"]==row["task"],
            "Wrong paired trajectory")
    cost_parts = ("probe_ns","observe_ns","check_ns","paid_ns","screen_ns")
    require(all(type(row[k]) is int and row[k]>=0 for k in cost_parts) and
            sum(row[k] for k in cost_parts) < row["elapsed_ns"],"Invalid timer")
    t = 81 if ref["hit"] is None else ref["hit"]
    forced = 0
    if arm in ("Fixed","Continue"):
        limit = runtime.fixed if arm=="Fixed" else 80
        stop, solved, routed, bought = min(t,limit), t<=limit, False, False
    else:
        a = expected[seed,"Selective" if arm=="Certified" else arm]
        stop, solved, routed, bought = a["stop"],a["success"],a["gate"],a["bought"]
        limit = a["limit"]
        if arm=="Certified" and routed:
            forced = runtime.check(ref["cheap"])
            bought = not forced
            if forced:
                require(limit==(runtime.cutoff if forced>0 else 10),"Incorrect certificate")
    require((row["stop"],row["solved"],row["routed"],row["bought"],row["forced"])==
            (stop,solved,routed,bought,forced),"Online and reference actions disagree")
    # Early successes take priority, so no limit was selected at that checkpoint.
    if t>10 and not (arm in ("Wait","WaitAll") and routed and t==15):
        require(row["limit"]==limit,"Wrong continuation decision")
    require((row["probe_ns"]>0)==bought and (row["paid_ns"]>0)==bought and
            (row["check_ns"]>0)==(arm=="Certified" and routed),"Acquisition accounting")
    require(row["accuracy"]==ref["accuracy"][:stop//5+1],"Monitored accuracy path changed")


def reports(folder,policies,rows):
    from .analysis import render
    raw = records(folder,test=True)
    expected = {k:reference_actions(policies[k][0],raw[k,"test"]) for k in TASKS}
    require(len(rows)==len(TASKS)*N*len(ARMS),"Incomplete timing blocks")
    require((folder/"started.json").read_text()==marker(folder),"Timing manifest changed")
    scored = []
    for r, (name,i,j,arm) in zip(rows,order()):
        require((r["task"],r["index"],r["order"],r["arm"])==(name,i,j,arm),"Timing order drift")
        audit(r,raw[name,"test"][i],expected[name],policies[name][1])
        secondary = raw[name,"test"][i]["secondary"] if r["solved"] else None
        scored.append(dict(r,secondary=secondary))
    return render(scored,json.loads((folder/"setup.json").read_text()))


def marker(folder):
    return encode(dict(lock=original.digest(folder/"lock.json"),blocks=len(TASKS)*N,
                       attempts=len(TASKS)*N*len(ARMS)))


def evaluate_timed(root,folder=OUT):
    models = verify(folder)
    store(folder/"started.json",marker(folder))
    data = {k:panels(k,root) for k in TASKS}
    targets = {k:goal(k) for k in TASKS}
    for k in TASKS:
        for arm in ARMS:
            attempt(k,data[k],"warm",2,targets[k],arm,models[k][1])
    with (folder/"timings.jsonl").open("x") as f:
        for k,i,j,arm in order():
            r = attempt(k,data[k],"test",i,targets[k],arm,models[k][1])
            f.write(encode(dict(r,order=j)))
            f.flush()
    # Each reference run is outside the timed comparison. Never use it to make an early decision.
    with (folder/"reference.jsonl").open("x") as f:
        for k in TASKS:
            for i in range(N):
                r = attempt(k,data[k],"test",i,targets[k])
                f.write(encode(r))
                f.flush()
    rows = list(map(json.loads,(folder/"timings.jsonl").read_text().splitlines()))
    for name,text in reports(folder,models,rows).items():
        store(folder/name,text)


def replay(folder=OUT):
    models = verify(folder)
    rows = list(map(json.loads,(folder/"timings.jsonl").read_text().splitlines()))
    for name,text in reports(folder,models,rows).items():
        require((folder/name).read_bytes()==text.encode(),"Report changed "+name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("develop","verify","time","replay"))
    parser.add_argument("root",nargs="?",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("develop","time"):
        if args.root is None:
            parser.error("Supply the verified archive folder")
        (develop if args.stage=="develop" else evaluate_timed)(args.root)
    else:
        (verify if args.stage=="verify" else replay)()
    print("Verified impact "+args.stage)
