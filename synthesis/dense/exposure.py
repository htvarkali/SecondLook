"""Post-study, coupled replays holding the incoming certificate and shuffle fixed."""
from collections import Counter
from pathlib import Path

import numpy as np

from model import N
from quota import blocks, draw, law
from audit_dense import base
from replay import load

HERE = Path(__file__).resolve().parent


def search(old, bits, quota, seed, block):
    gen = blocks(old,len(bits),quota,seed,block)
    ids = next(gen)
    batches = []
    outside = np.ones(len(bits),dtype=bool)
    outside[old] = False
    prefetched = 0
    switched = False
    while True:
        batches.append(tuple(map(int,ids)))
        if not outside[ids[0]]:
            switched = True
        if not switched:
            prefetched += int(bits[ids].sum())
        try:
            ids = gen.send(bits[ids])
        except StopIteration as done:
            return batches,done.value,prefetched


def coupled(old, bits, quota, seed, block=1024):
    """Compare the two rules at one state, without resetting the actual history."""
    baseline,first,_ = search(old,bits,0,seed,block)
    altered,second,h = search(old,bits,quota,seed,block)
    a = len(old)-int(bits[old].sum())
    if (first is None) != (second is None):
        raise ValueError("Inconsistent result")
    same = Counter(baseline)==Counter(altered)
    if (h<a or first is None) and not same:
        raise ValueError("Violation of matched chunk invariant")
    return dict(lost=a,prefetch=h,quota=quota,pass_now=first is None,
                same=same,changed=baseline!=altered), (baseline,first), (altered,second)


def inspect():
    plan = load(HERE/"development/freeze.json")["plan"]
    k = N-plan["target"]+1
    masses = law(k,N-k,128)
    result = {}
    for arm in ("old","quota"):
        table = []
        for i in range(24):
            entry = load(HERE/"results"/f"{i:02d}.json.gz")
            row = entry["rows"][arm]
            if len(row["checks"])<2:
                continue
            old = np.flatnonzero(base.ref.bits(entry["full"]["64"]))[:k]
            for q in row["checks"][1:]:
                step = q["step"]
                bits = base.ref.bits(entry["full"][str(step)])
                seed = row["seed"]*1000+step
                counts,baseline,altered = coupled(old,bits,draw(masses,seed),seed+1)
                purchased,old = baseline if arm=="old" else altered
                if q["flips"] or list(map(len,purchased))!=q["chunks"]:
                    raise ValueError("Coupling does not reproduce the observed lengths")
                table.append(counts)
        result[arm] = table
    return result


if __name__=="__main__":
    first = Counter(load(HERE/"results"/f"{i:02d}.json.gz")["rows"]["full"]["hit"] for i in range(24))
    print("First hits",first)
    for arm,rows in inspect().items():
        failures = [r for r in rows if not r["pass_now"]]
        print(arm,len(rows),"same chunks",sum(r["same"] for r in rows),
              "changed order",sum(r["changed"] for r in rows))
        print("failures",len(failures),"prefetch below loss",
              sum(r["prefetch"]<r["lost"] for r in failures))
        for key in ("lost","prefetch","quota"):
            print(key,[r[key] for r in failures])
