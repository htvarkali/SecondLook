"""One pilot, one anchored run, and an offline replay of the Covertype study."""
import argparse
from pathlib import Path

import torch

from pilot import ROOT, develop, fit, engine, N
from model import dataset
from run_dense import ARMS, BASE, STARTS, rotation, setup, trial
from audit_dense import check_group, require, allocation
from analysis_dense import summarize
from bench import now, save, digest, environment
from replay import load

FILES = ("PROTOCOL.md","pilot.py","model.py","run_dense.py","audit_dense.py","quota.py",
         "analysis_dense.py","study_dense.py","../scale/audit_scale.py","../scale/network.py",
         "../scale/engine.py","../scale/fitting.py","../scale/partition.py","../scale/bench.py",
         "../scale/replay.py","../scale/stats_scale.py","../priority/study.py",
         "../priority/search.py","../priority/analyze.py")


def version():
    return {f:digest((ROOT/f).read_bytes()) for f in FILES}


def finish(records):
    summary = summarize(records)
    summary["turnover"] = {
        arm:{name:sum(r[name] for r in records[arm]) for name in ("transitions","outside_cap")}
        for arm in ("old","quota")
    }
    return summary


def phase(folder,name,files):
    require(set(p.name for p in folder.iterdir() if not p.name.startswith("."))==
            {name,"session.json",*files},"Unexpected receipt set")
    result = load(folder/name)
    require(result["files"]=={f:digest((folder/f).read_bytes()) for f in ["session.json",*files]},
            "Receipt integrity")
    session = load(folder/"session.json")
    require(session["sources"]==version() and session["environment"]["threads"]==1
            and session["utc"]<=result["utc"],"Session mismatch")
    return session,result


def choices(refit):
    folder = ROOT/"development"
    session,result = phase(folder,"freeze.json",["pilot.json.gz"])
    require(session["phase"]=="develop" and session["anchor"] is None,"Invalid pilot")
    if refit:
        require(fit(load(folder/"pilot.json.gz"))==result["plan"],"Refit mismatch")
    return session["inputs"],result,digest((folder/"freeze.json").read_bytes())


def replay(test):
    inputs,frozen,anchor = choices(True)
    print("Reproduced pilot",anchor)
    if not test:
        return
    folder = ROOT/"results"
    session,result = phase(folder,"complete.json",[f"{i:02}.json.gz" for i in range(STARTS)])
    require(session["inputs"]==inputs and session["phase"]=="evaluate"
            and session["utc"]>=frozen["utc"] and session["anchor"]==anchor,"Freeze mismatch")
    records = {a:[] for a in ARMS}
    previous = session["utc"]
    prices = load(folder/"00.json.gz")["prices"]
    for i in range(STARTS):
        group = load(folder/f"{i:02}.json.gz")
        require(previous<=group["utc"]<=result["utc"],"Time order")
        previous = group["utc"]
        for arm,row in check_group(group,i,frozen["plan"],prices).items():
            records[arm].append(row)
    require(finish(records)==result["summary"],"Summary mismatch")
    print("All paired decisions, costs and comparisons reproduced")


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase=="replay":
        replay(args.test)
        return
    dev = args.phase=="develop"
    if not dev:
        inputs,frozen,anchor = choices(False)
        require(anchor==args.anchor,"Wrong pilot")
    out = ROOT/("development" if dev else "results")
    if out.exists():
        raise FileExistsError(out)
    sources = version()
    train,panel,data = dataset(args.data,dev)
    if not dev:
        require(data==inputs,"Inconsistent split or scaling")
    out.mkdir()
    session = dict(utc=now(),phase=args.phase,inputs=data,sources=sources,
                   environment=environment(),anchor=None if dev else anchor)
    files = {"session.json":save(out/"session.json",session)}
    # Warm the same dense and proxy code on a synthetic pair before collecting.
    import model
    fake = (torch.zeros((24000,54)),torch.zeros(24000,dtype=torch.long))
    net,opt,batches = model.prepare(896001,24000,.03)
    for b in batches[:3]:
        model.update(net,opt,fake,b)
    model.read(net,fake,0,N)
    model.proxy(896001,fake,tuple(x[:N] for x in fake))
    del net,opt,batches,fake
    if dev:
        data = develop(train,panel)
        files["pilot.json.gz"] = save(out/"pilot.json.gz",data)
        plan = fit(data)
        print("SL5",save(out/"freeze.json",dict(plan=plan,files=files,utc=now())))
        return
    require(session["utc"]>=frozen["utc"],"Clock ordering")
    plan = frozen["plan"]
    limits,prices = setup(plan)
    records = {a:[] for a in ARMS}
    for i,order in enumerate(rotation()):
        group = {}
        for arm in order:
            group[arm] = trial(BASE+i,train,panel,arm,plan,limits.get(arm),
                               allocation(prices.get(arm,0),i))
        record = dict(engine.compress(group),index=i,order=order,prices=prices,utc=now())
        name = f"{i:02}.json.gz"
        files[name] = save(out/name,record)
        for arm,row in check_group(record,i,plan,prices).items():
            records[arm].append(row)
        print("paired",i,flush=True)
    print("SL5",save(out/"complete.json",dict(files=files,utc=now(),summary=finish(records))))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("develop","evaluate","replay"))
    parser.add_argument("--anchor")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--test",action="store_true",help="Replay both phases")
    run(parser.parse_args())
