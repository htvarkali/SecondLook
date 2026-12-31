"""Verify a release from its raw clocks, bit vectors and policy receipts."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from bench import signature, digest, HERE, ARMS, TESTS, TASKS, STARTS, audit_group, rotation, summarize
from fitting import fit, PILOTS, OPTIONS
from network import N, GRID


def require(condition, error):
    if not condition:
        raise ValueError(error)


def load(path):
    raw = path.read_bytes()
    if path.suffix==".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def phase(folder,name,expected):
    final = load(folder/name)
    session = load(folder/"session.json")
    files = final["files"]
    require(set(files)==expected|{"session.json"}, "Missing receipts")
    require({f.name for f in folder.iterdir() if not f.name.startswith(".")}==set(files)|{name},
            "Unexpected files")
    for filename,value in files.items():
        require(digest((folder/filename).read_bytes())==value, "Receipt hash mismatch")
    require(session["sources"]==signature()==final["sources"],"Modified source")
    require(session["inputs"]==final["inputs"] and session["anchor"]==final["anchor"],"Wrong inputs")
    require(session["environment"]["threads"]==1 and session["utc"]<=final["utc"],"Phase mismatch")
    return session,final


def development(folder,refit=False):
    session,final = phase(folder,"freeze.json",{t+".json.gz" for t in TASKS})
    require(session["phase"]=="develop" and session["anchor"] is None,"Wrong phase")
    for j,t in enumerate(TASKS):
        data = load(folder/(t+".json.gz"))
        base = 530000+100*j
        require([x["rate"] for x in data["options"]]==list(OPTIONS),"Optimizer omission")
        for cfg in data["options"]:
            require([r["seed"] for r in cfg["fits"]]==[base,base+1],"Calibration seeds")
        require([r["seed"] for r in data["rows"]]==list(range(base+10,base+10+PILOTS)),"Pilot seeds")
        for r in data["rows"]:
            require(len(r["errors"])==len(GRID) and min(r["checks"]+r["train"])>0,"Pilot clocks")
            for packed,scores in zip(r["errors"],r["scores"],strict=True):
                errors = np.unpackbits(np.frombuffer(bytes.fromhex(packed),np.uint8))
                values = np.frombuffer(bytes.fromhex(scores),"<f4")
                require(len(values)==len(errors)==N and np.isfinite(values).all(),"Margin shape")
                require(np.all((values==0)|((values<0)==errors)), "Wrong margin sign")
        if refit:
            require(fit(data)==final["tasks"][t], "Rebuilt policy differs")
    return final


def audit(folder,freeze):
    session,final = phase(folder,"complete.json",
                          {f"{t}-{i:02d}.json.gz" for t in TASKS for i in range(STARTS)})
    require(session["phase"] in ("ci","local"), "Wrong execution mode")
    require(session["inputs"]==freeze["inputs"] and session["utc"]>=freeze["utc"], "Split or ordering")
    require(session["anchor"]==digest((HERE/"development"/"freeze.json").read_bytes()),"Freeze mismatch")
    timestamp = session["utc"]
    output = {}
    for task in TASKS:
        records = {k:[] for k in ARMS}
        prices = None
        for i,order in enumerate(rotation(task)):
            row = load(folder/f"{task}-{i:02d}.json.gz")
            require(row["index"]==i and row["task"]==task and row["order"]==order,"Bad rotation")
            require(timestamp<=row["utc"]<=final["utc"],"Out-of-order clock")
            timestamp = row["utc"]
            if prices is None:
                prices = row["prices"]
            require(row["prices"]==prices,"Table charge changed")
            for arm,v in audit_group(row,task,i,freeze["tasks"][task],prices).items():
                records[arm].append(v)
        for arm in TESTS:
            billed = sum(r["setup_ns"] for r in records[arm])
            raw = sum(load(folder/f"{task}-{i:02d}.json.gz")["rows"][arm]["setup"] for i in range(STARTS))
            require(billed==raw+prices[arm], "Unreconciled table bill")
        output[task] = summarize(records)
    require(output==final["tasks"],"Results do not reproduce")
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("folders",nargs="*",type=Path)
    args = parser.parse_args()
    frozen = development(HERE/"development",args.refit)
    for directory in args.folders:
        results = audit(directory,frozen)
        print(directory.name,{t:(v["method"],v["strongest"]) for t,v in results.items()})
    print("All requested checks passed")
