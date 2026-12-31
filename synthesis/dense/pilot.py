"""Select the operating point and partitions without touching evaluation starts."""
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"scale"))
import engine
import fitting
from network import update, read, margins
from partition import optimize

from model import GRID, N, prepare, proxy

PILOT = 864000
RATES = (0.01, 0.03, 0.08)


def path(seed, train, panel, rate):
    begin = clock()
    net, opt, batches = prepare(seed,len(train[0]),rate)
    last = clock()
    row = dict(seed=seed,setup=last-begin,params=sum(p.numel() for p in net.parameters()),
               train=[],scores=[],checks=[],errors=[])
    for step,batch in enumerate(batches,1):
        update(net,opt,train,batch)
        if step in GRID:
            before = clock()
            bits, logits = read(net,panel,0,N)
            after = clock()
            row["train"].append(before-last)
            row["checks"].append(after-before)
            row["errors"].append(engine.pack(bits))
            row["scores"].append(margins(logits,panel[1]).astype("<f4").tobytes().hex())
            last = clock()
    row["proxy"] = proxy(seed,train,panel).astype("<f4").tobytes().hex()
    return row,net


def fit(data):
    plan = fitting.fit(data)
    ranks = []
    for row in data["rows"]:
        ids = np.frombuffer(bytes.fromhex(row["proxy"]),"<f4").argsort(kind="stable")
        for value in row["errors"]:
            pos = np.flatnonzero(engine.unpack(value)[ids])
            budget = N-plan["target"]
            if len(pos) <= budget:
                ranks.append(N)
                break
            ranks.append(int(pos[budget])+1)
    prices = {int(k): float(np.mean(v)) for k,v in data["prices"]["plain"].items()}
    plan["rules"]["proxy"] = optimize(ranks,prices)
    k = N-plan["target"]+1
    if not 128 <= k <= N-128:
        raise ValueError("Pilot incompatible with turnover cap")
    return plan


def develop(train, panel):
    options = []
    for rate in RATES:
        fits = []
        for seed in (PILOT,PILOT+1):
            net,opt,batches = prepare(seed,len(train[0]),rate)
            begin = clock()
            for b in batches[:120]:
                update(net,opt,train,b)
            duration = clock()-begin
            err,_ = read(net,panel,0,N)
            fits.append(dict(ns=duration,correct=N-int(err.sum()),seed=seed))
        options.append(dict(rate=rate,fits=fits))
    rows = []
    for i in range(8):
        row,net = path(PILOT+10+i,train,panel,fitting.choose(options))
        rows.append(row)
        print("pilot",i,flush=True)
    return dict(options=options,rows=rows,prices=fitting.prices(net,panel))
