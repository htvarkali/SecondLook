"""Collect a single local development run or a frozen performance comparison."""
import argparse
import base64
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import platform
import sys

import torch
import numpy as np
import engine
from engine import ARMS, STARTS, TESTS, build, charge, compress, rotation, seed, trial
from network import digest, dataset, prepare, update, read, N, TASKS
from fitting import tune
from audit_scale import audit_group
from stats_scale import summarize

HERE = Path(__file__).resolve().parent
FILES = ("bench.py","engine.py","network.py","partition.py","fitting.py","stats_scale.py",
         "audit_scale.py","PROTOCOL.md","../priority/search.py","../priority/study.py",
         "../priority/analyze.py","../../.github/workflows/scale-check.yml")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def signature():
    return {f:digest((HERE/f).read_bytes()) for f in FILES}


def save(path,obj,emit=False):
    raw = json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if path.suffix==".gz":
        raw = gzip.compress(raw,compresslevel=3,mtime=0)
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if emit:
        blob = base64.b64encode(raw).decode()
        for j in range(0,len(blob),3800):
            print("SL4",path.name,j//3800,blob[j:j+3800],flush=True)
    return digest(raw)


def warmup(task):
    net,opt,idx = prepare(task,204711,30000,.025)
    x = torch.arange(32,dtype=torch.int32).repeat(30000,1)
    fake = (x,torch.zeros(len(x),dtype=torch.long))
    for i in idx[:4]:
        update(net,opt,fake,i)
    read(net,fake,0,N)


def environment():
    cpu = platform.machine()
    if sys.platform=="linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":",1)[1].strip()
                break
    return dict(machine=platform.machine(),os=platform.system(),cpu=cpu,
                python=platform.python_version(),torch=str(torch.__version__),
                numpy=np.__version__,threads=torch.get_num_threads())


def evaluate(task,plan,train,panel,folder,files,send):
    records = {a:[] for a in ARMS}
    bounds,prices = {},{}
    for arm in TESTS:
        bounds[arm],prices[arm] = build(plan,arm)
    for i,order in enumerate(rotation(task)):
        run = seed(task,i)
        group = {}
        for arm in order:
            group[arm] = trial(task,run,train,panel,arm,plan,bounds.get(arm),
                               charge(prices.get(arm,0),i))
        record = dict(compress(group),task=task,index=i,order=order,prices=prices,utc=now())
        name = f"{task}-{i:02d}.json.gz"
        files[name] = save(folder/name,record,send)
        print(task,i,flush=True)
        for arm,row in audit_group(record,task,i,plan,prices).items():
            records[arm].append(row)
    return summarize(records)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dev = args.phase=="develop"
    send = args.phase=="ci"
    folder = args.out
    if folder.exists():
        raise FileExistsError("The folder already exists")
    version = signature()
    anchor = None
    if not dev:
        freeze = HERE/"development"/"freeze.json"
        anchor = digest(freeze.read_bytes())
        metadata = json.loads(freeze.read_bytes())
        if not send and anchor!=args.anchor:
            raise ValueError("Changed freeze digest")
        if metadata["sources"]!=version:
            raise ValueError("Changed sources")
        for f,d in metadata["files"].items():
            if digest((freeze.parent/f).read_bytes())!=d:
                raise ValueError("Changed development receipts")
    train,panel,inputs = dataset(args.data,dev)
    if not dev and inputs!=metadata["inputs"]:
        raise ValueError("Unexpected split or vocabulary")
    folder.mkdir(parents=True)
    session = dict(utc=now(),phase=args.phase,environment=environment(),anchor=anchor,
                   sources=version,inputs=inputs,revision=os.environ.get("GITHUB_SHA") if send else None)
    files = {"session.json":save(folder/"session.json",session,send)}
    results = {}
    for task in TASKS:
        warmup(task)
        if dev:
            data,plan = tune(task,train,panel)
            name = task+".json.gz"
            files[name] = save(folder/name,data)
            results[task] = plan
            print(task,plan["params"],plan["target"],plan["rate"],flush=True)
        else:
            results[task] = evaluate(task,metadata["tasks"][task],train,panel,folder,files,send)
    final = dict(utc=now(),files=files,tasks=results,sources=version,inputs=inputs,anchor=anchor)
    path = folder/("freeze.json" if dev else "complete.json")
    print("SLDONE",save(path,final,send),flush=True)
    if not dev:
        for result in results.values():
            if any(a["mismatch"] or a["invalid"] for a in result["arms"].values()):
                raise RuntimeError("Prediction disagreement. Inspect the complete receipts.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["develop","local","ci"])
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--anchor")
    parser.add_argument("--data",type=Path)
    run(parser.parse_args())
