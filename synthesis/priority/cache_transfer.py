"""Retrospective transfer of two fixed inspection fractions to four CNN streams.

Order is learned on earlier full starts only. Inputs are correctness bits.
This is a static price calculation with an existing cache, never a new timing.
"""
from fractions import Fraction as F
from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import bits, require
from fixed_order import prices
from price_limits import SCALE, bounds, interval, power, uniform_column

ROOT = Path(__file__).resolve().parents[2]
SIZE = 6000
TARGET = {"noisy100":486, "tiny200":117}
PAIRS = [(750,2500),(1500,3000)]


def records(folder):
    data = (ROOT/folder/"results"/"attempts.jsonl").read_bytes()
    receipt = json.loads((ROOT/folder/"results"/"session.json").read_bytes())
    calibration = json.loads((ROOT/"late"/"calibration"/"session.json").read_bytes())
    require(receipt["splits"] == calibration["splits"], "Changed ordered panel")
    require(hashlib.sha256(data).hexdigest() == receipt["sha256"], "Changed starts")
    result = {}
    for line in data.splitlines():
        r = json.loads(line)
        if r["arm"] == "full":
            result.setdefault((r["task"],r["model"]),[]).append(r)
    return result, hashlib.sha256(data).hexdigest()


def correct(row):
    target = TARGET[row["task"]]
    checks = row["checks"]
    step = {"noisy100":140, "tiny200":100}[row["task"]]
    require([q["step"] for q in checks] == list(range(step,row["stop"]+1,10)), "Bad grid")
    values = np.stack([bits(q["bits"]) for q in checks])
    require(values.shape[1]==SIZE and all(q["images"]==SIZE for q in checks), "Incomplete panel")
    totals = values.sum(axis=1)
    require(totals.tolist()==[q["count"] for q in checks], "Invalid count")
    require(all(totals[:-1]<target) and bool(totals[-1]>=target)==row["solved"]
            and (row["solved"] or row["stop"]==240), "Wrong first hit")
    return values


def cache_order(paths):
    votes = np.stack([p[-1] for p in paths]).sum(axis=0,dtype=int)
    ties = np.random.default_rng(115001).permutation(votes.size)
    return np.lexsort((ties,-votes))


@cache
def uniform_limits(target, totals):
    """Bound all uniform lengths by 100 consecutive bins of 60 items."""
    e = SIZE-target
    failures = F(sum(k>e for k in totals),len(totals))
    grid = range(60,SIZE,60)
    caps = [uniform_column(SIZE,h,e,totals) for h in grid]
    den = SCALE*len(totals)
    single = max(F(v*(SIZE-h),SIZE*den) for h,v in zip(grid,caps))
    enlarged = [min(failures,F(v+len(totals),den)) for v in caps]+[failures]
    rewards = [F(SIZE-h+59,SIZE) for h in range(60,SIZE+1,60)]
    _,upper = bounds(enlarged,rewards)
    return interval(single)[0],interval(upper)[1]


def priced_panel(order, matrix, target, totals):
    allowed = SIZE-target
    ordered = matrix[:,order]
    # An item can be skipped only when the count rule rejects the checkpoint.
    results = []
    for a,n in PAIRS:
        group = a-ordered[:,:a].sum(axis=1).astype(int)
        low = sum(int(SCALE*power(SIZE-a,n-a,allowed-int(c),k-int(c),False))
                  for c,k in zip(group,totals))
        value = F((SIZE-n)*low,SIZE*SCALE*len(totals))
        results.append(dict(group=a, length=n,
                            price=[interval(value)[0],interval(value+F(1,SCALE))[1]],
                            share_of_correct=float(ordered[:,:a].sum()/ordered.sum())))
    # Deterministic order with the same scores and free additional reads.
    def free_price(sequence):
        times = []
        for row,k in zip(sequence,totals):
            if k<=allowed:
                times.append(SIZE+1)
            else:
                times.append(int(np.flatnonzero(row==0)[allowed])+1)
        return interval(prices(times,SIZE,F(1,100))[1])
    return dict(free_fixed_order=free_price(ordered),
                free_reversed_order=free_price(ordered[:,::-1]),policies=results)


def cell(source, test, target):
    src = sorted(source,key=lambda r:r["seed"])
    require(len(test)==36 and len(src)>=4 and
            len({r["seed"] for r in src+test})==len(src)+len(test), "Unexpected seed overlap")
    matrix = np.concatenate([correct(row) for row in test])
    totals = tuple((SIZE-matrix.sum(axis=1).astype(int)).tolist())
    single,upper = uniform_limits(target,totals)
    groups = {}
    for tag,selected in (("last_four",src[-4:]),("all",src)):
        ranking = cache_order([correct(row) for row in selected])
        groups[tag] = dict(seeds=[r["seed"] for r in selected],
                           **priced_panel(ranking,matrix,target,totals))
    return dict(checks=len(totals),failures=sum(k>SIZE-target for k in totals),
                uniform_stride60_single_lower=single,uniform_all_upper=upper,
                cache=groups)


def main():
    source,sha = records("readcost")
    digests = {"readcost":sha}
    panels = {}
    for network,study in (("plain","plaincheck"),("residual","replicate")):
        test,digests[study] = records(study)
        for task,target in TARGET.items():
            panels[f"{network}-{task}"]=cell(source[task,network],test[task,network],target)
    print(json.dumps(dict(hashes=digests,scale=SCALE,panels=panels),indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
