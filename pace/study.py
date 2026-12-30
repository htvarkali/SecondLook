"""Fit once, freeze on review, then compare live validation schedules on paired starts."""
import argparse
from hashlib import sha256
import json
import math
import platform
from pathlib import Path
from random import Random
from time import perf_counter_ns as tick

import torch
import numpy as np
import sklearn

from impact.study import source_hashes, encode, store, require
from impact.data import ARCHIVES
from . import training as tr
from .policy import ARMS, fit, rate_choice, deploy, measure_all
from .pilot import RATES

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
PHASES = {"fit": 64, "calibrate": 128, "test": 192, "warm": 2}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    local = {f"pace/{p.name}": digest(p) for p in BASE.iterdir()
             if p.is_file() and (p.suffix == ".py" or p.name in {"pilot.jsonl", "PROTOCOL.md", "THEORY.md", "CENSORED.md"})}
    return dict(source_hashes(), **local)


def seed(task, split, index):
    require(0 <= index < PHASES[split], "Invalid trial index")
    return 681000000 + 100000*tr.TASKS.index(task) + 10000*list(PHASES).index(split) + index


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def validate(r, task, run_seed, rate, shadow=False, stats=False, held=False):
    target = json.loads(tr.PILOT.read_text())[task]["target"]
    require((r["task"], r["seed"], r["target"], r["lr"]) == (task, run_seed, target, rate),
            "Trial identity changed")
    require(0 < r["validation_ns"] < r["elapsed_ns"] < 60_000_000_000, "Invalid clock")
    times = [t for t,_ in r["checks"]]
    require(times == sorted(set(times)) and times[0] == 0 and set(times) <= tr.GRID
            and times[-1] == r["steps"] and all(type(n) is int and 0<=n<=520 for _,n in r["checks"]),
            "Malformed validation log")
    hit = next((t for t,n in r["checks"] if n >= target), None)
    require(r["hit"] == hit and r["steps"] == (80 if shadow or hit is None else hit),
            "Incorrect termination")
    require(len(r["stats"]) == (r["steps"] if stats else 0)
            and all(math.isfinite(loss) and 0<=c<=64 for loss,c in r["stats"]), "Invalid training signal")
    if held and hit is not None:
        require(0 <= r["holdout"] <= 1, "Missing secondary score")
    else:
        require(r["holdout"] is None, "Unexpected secondary evaluation")


def dense(r):
    require([t for t,_ in r["checks"]] == list(range(0, r["steps"]+1, 5)), "Sparse reference")


def pilots(task):
    inputs = json.loads(tr.PILOT.read_text())[task]["pilots"]
    raw = read(BASE / "pilot.jsonl")
    require(len(raw) == 96 and {r["task"] for r in raw} == set(tr.TASKS), "Pilot count")
    by_key = {(r["seed"],r["lr"]): r for r in raw if r["task"] == task}
    rows = []
    for src in inputs:
        for rate in RATES:
            r = by_key[src["seed"],rate]
            validate(r, task, src["seed"], rate)
            dense(r)
            if rate == .003:
                require([c for _,c in r["checks"]] == src["counts"][:len(r["checks"])], "Pilot drift")
            rows.append(r)
    return rows


def append(stream, r):
    stream.write(encode(r))
    stream.flush()


def reconstruct(folder, selection=None):
    records = read(folder/"paths.jsonl")
    tasks = {}
    require(len(records) == sum(PHASES[x] for x in ("fit","calibrate"))*len(tr.TASKS), "Missing paths")
    for task in tr.TASKS:
        pilot = pilots(task)
        rate = rate_choice(pilot)
        groups = {}
        for split in ("fit","calibrate"):
            rows = [r for r in records if r["task"] == task and r["split"] == split]
            require(len(rows) == PHASES[split], "Split count")
            for i,r in enumerate(rows):
                validate(r, task, seed(task, split, i), rate, shadow=split=="fit", stats=split=="calibrate")
                dense(r)
            groups[split] = rows
        t0 = tick()
        spec = fit(groups["fit"],groups["calibrate"])
        ns = tick() - t0 if selection is None else selection[task]["selection_ns"]
        require(0 < ns < 60_000_000_000, "Selection timing missing")
        development = ns + sum(r["elapsed_ns"] for g in groups.values() for r in g)
        tasks[task] = dict(spec, rate=rate, selection_ns=ns, development_ns=development,
                           pilot_ns=sum(r["elapsed_ns"] for r in pilot))
    environment = dict(cpu=platform.machine(), os=platform.system(), python=platform.python_version(),
                       torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
                       torch_threads=torch.get_num_threads())
    return dict(tasks=tasks, sources=sources(), data=ARCHIVES, paths=digest(folder/"paths.jsonl"),
                environment=environment, order=sha256(encode(list(order())).encode()).hexdigest())


def develop(root, folder=OUT):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "paths.jsonl").open("x") as stream:
        for task in tr.TASKS:
            rate = rate_choice(pilots(task))
            tr.run(task,seed(task,"warm",0),measure_all,rate,root=root)
            for split in ("fit","calibrate"):
                for i in range(PHASES[split]):
                    r = tr.run(task, seed(task,split,i), None if split=="fit" else measure_all,
                               rate, root=root, shadow=split=="fit")
                    append(stream, dict(r,split=split))
    store(folder / "freeze.json", encode(reconstruct(folder)))


def verify(folder=OUT, enforce_environment=False):
    lock = json.loads((folder/"freeze.json").read_text())
    replayed = reconstruct(folder,lock["tasks"])
    if not enforce_environment:
        # Allow independent evidence checks on a different machine. Never used for timing.
        replayed["environment"] = lock["environment"]
    require(lock == replayed, "Policy, environment or source drift")
    return lock


def order():
    rng = Random(891203)
    for i in range(PHASES["test"]):
        for task in rng.sample(tr.TASKS, len(tr.TASKS)):
            for j,arm in enumerate(rng.sample(ARMS, len(ARMS))):
                yield task,i,j,arm


def rate_for(arm, spec):
    return .003 if arm == "Original" else spec["rate"]


def audit(rows, shadows, lock):
    expected = list(order())
    require(len(rows)==len(expected) and len(shadows)==len(expected)//len(ARMS), "Incomplete paired study")
    refs = {}
    for task in tr.TASKS:
        rate = lock["tasks"][task]["rate"]
        records = [r for r in shadows if r["task"]==task]
        require(len(records)==PHASES["test"], "Shadow count")
        for i,r in enumerate(records):
            validate(r,task,seed(task,"test",i),rate,shadow=True)
            dense(r)
            refs[task,i] = dict(r["checks"])
    for r,(task,i,j,arm) in zip(rows, expected):
        spec = lock["tasks"][task]
        rate = rate_for(arm,spec)
        require((r["index"],r["position"],r["arm"]) == (i,j,arm), "Timing order changed")
        validate(r,task,seed(task,"test",i),rate,stats=arm=="Adaptive",held=True)
        schedule = deploy(spec,arm)
        if schedule is None:
            dense(r)
        else:
            selected = [0]
            for t in range(5,r["steps"]+1,5):
                if t==80 or (schedule(t,r["stats"][:t],[]) if callable(schedule) else t in schedule):
                    selected.append(t)
            require([t for t,_ in r["checks"]]==selected, "Policy replay failed")
        if rate==spec["rate"]:
            require(all(refs[task,i][t]==n for t,n in r["checks"]), "Monitored trajectory changed")
    by_stop = {}
    for r in rows:
        key = r["seed"],r["lr"],r["hit"]
        require(by_stop.setdefault(key,r["holdout"])==r["holdout"], "Secondary score mismatch")


def reports(folder, lock):
    from .analysis import render
    require((folder/"started.json").read_text()==encode({"freeze":digest(folder/"freeze.json")}),
            "Unknown evaluation base")
    rows = read(folder/"paired.jsonl")
    audit(rows, read(folder/"shadow.jsonl"), lock)
    return render(rows, lock)


def evaluate(root, folder=OUT):
    lock = verify(folder, enforce_environment=True)
    store(folder/"started.json",encode({"freeze":digest(folder/"freeze.json")}))
    rules = {(task,arm): deploy(spec,arm) for task,spec in lock["tasks"].items() for arm in ARMS}
    for (task,arm),policy in rules.items():
        tr.run(task,seed(task,"warm",1),policy,rate_for(arm,lock["tasks"][task]),root=root)
    with (folder/"paired.jsonl").open("x") as stream:
        for task,i,j,arm in order():
            r = tr.run(task,seed(task,"test",i),rules[task,arm],rate_for(arm,lock["tasks"][task]),
                       root=root,evaluate=True)
            append(stream,dict(r,index=i,position=j,arm=arm))
    with (folder/"shadow.jsonl").open("x") as stream:
        for task in tr.TASKS:
            for i in range(PHASES["test"]):
                append(stream,tr.run(task,seed(task,"test",i),None,lock["tasks"][task]["rate"],
                                     root=root,shadow=True))
    for name,text in reports(folder,lock).items():
        store(folder/name,text)


def replay(folder=OUT):
    for name,text in reports(folder,verify(folder)).items():
        require((folder/name).read_bytes()==text.encode(), "Changed report "+name)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("develop","verify","time","replay"))
    parser.add_argument("data", type=Path, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase in ("develop","time"):
        if not args.data:
            parser.error("Verified archives required")
        (develop if args.phase=="develop" else evaluate)(args.data)
    else:
        (verify if args.phase=="verify" else replay)()
    print("Verified pace "+args.phase)
