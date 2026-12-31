"""Reconstruct the fast study from charged clocks, reference paths and bits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import os
import numpy as np

from design import (HERE, ARMS, TASKS, COMMON, LATER, FROZEN, SOURCE, REPEATS, sha,
                    policy, underlying, settings, orders, seed)
import audit as a
from audit import require, read, rate, saving
import cutoff
import search


def transcript(r):
    """Remove all clocks while retaining prediction, ranking and stop decisions."""
    return (r["scores"], r["switched"],
            [(row["seed"],row["hit"],[(q["step"],q["rejected"],q["errors"],q["chunks"])
                                      for q in row["checks"]]) for row in r["rows"]])


def table_args(spec, target):
    if not spec or spec.get("kind")=="bet":
        return set()
    group = spec["census"]
    return {(a.N-group,n-group,a.N-target,p) for n,p in
            zip(spec["lengths"],spec["spends"],strict=True)}


def check_tables(tables):
    for t in sorted(tables):
        require(cutoff.cutoffs(*t)==search.cutoffs(*t), "Cutoff mismatch "+str(t))
    return sum(t[2]+1 for t in tables)


def checks(record, full, task, base, arm, plan, prices, tables):
    actual = underlying(arm)
    require(record["variant"]==arm, "Incorrect intervention")
    chosen = policy(plan, arm)
    counts = a.campaign_audit(record,full,chosen,prices,task,actual,base)
    rules, target = plan["rules"],plan["target"]
    if actual not in ("full","late"):
        tables.update(table_args(rules["uniform"],target))
        if record["switched"]:
            spec = rules[actual]
            if actual=="union":
                spec = a.union_rule(spec,[a.decode(x,True) for x in record["scores"]])
            tables.update(table_args(spec,target))
    verified_late = []
    for r in full["rows"]:
        verified_late.append(next((q["step"] for q in r["checks"]
            if q["step"]>=plan["late"] and a.bits(q["errors"]).sum()<=a.N-target),None))
    if arm in LATER:
        counts["late_grid_changes"] = sum(row["hit"]!=expected for row,expected in
                                         zip(record["rows"],verified_late,strict=True))
    return counts


def contrast(x, y, draws, col):
    def ratio(v,idx):
        return rate(v[idx,0],v[idx,col])
    usable = (x[draws,col].sum(1)>0) & (y[draws,col].sum(1)>0)
    def rates(v):
        return v[draws,0].sum(1)[usable]/v[draws,col].sum(1)[usable]
    pct = 100*(1-rates(x)/rates(y))
    return dict(percent=saving(ratio(x,slice(None)),ratio(y,slice(None))),
                ci975=np.quantile(pct,[.0125,.9875]).tolist() if pct.size else [None,None],
                undefined=int((~usable).sum()),
                halves=[saving(ratio(x,b),ratio(y,b)) for b in (slice(12),slice(12,None))])


def summarize(records, task, equal):
    totals = {k:sum(v,Counter()) for k,v in records.items()}
    arrays = {k:np.array([(c["elapsed_ns"],c["verified"],c["strict"]) for c in v])
              for k,v in records.items()}
    arms = {}
    for key, t in totals.items():
        components = {k.removesuffix("_ns"):rate(t[k]/1e6,t["verified"]) for k in a.COMPONENTS}
        counts = ("verified","strict","false_rejects","first_differences","disagreements",
                  "invalid_hits","lost","delayed","delay_updates","late_grid_changes",
                  "items","checks","switches","anchor_hits","rejections","elapsed_ns")
        arms[key] = dict(starts=REPEATS*8,ms_per_hit=rate(t["elapsed_ns"]/1e6,t["verified"]),
                         strict_ms=rate(t["elapsed_ns"]/1e6,t["strict"]),
                         ms_components=components,**{k:t[k] for k in counts})
    rng = np.random.default_rng(152001+TASKS.index(task))
    idx = rng.integers(REPEATS,size=(20_000,REPEATS))
    def compare(x, y):
        return dict(**contrast(arrays[x],arrays[y],idx,1),
                    strict=contrast(arrays[x],arrays[y],idx,2))
    vs = {k:compare("margin",k) for k in ARMS if k!="margin"}
    late = {k:compare("late_margin",k) for k in LATER if k!="late_margin"}
    def won(c):
        return c["percent"] is not None and c["percent"]>=3 and c["ci975"][0]>0
    clean = all(not (arms[k]["disagreements"] or arms[k]["first_differences"]) for k in COMMON)
    safe = all(not (arms[k]["disagreements"] or arms[k]["late_grid_changes"]) for k in LATER)
    method = equal and clean and arms["full"]["verified"]>=144 and won(vs["full"]) and won(vs["uniform"])
    return dict(arms=arms,primary_vs=vs,late_margin_vs=late,equivalent=equal,
                systems=equal and won(vs["legacy"]),method=method,
                strongest=method and all(won(v) for k,v in vs.items() if k!="legacy"),
                later=safe and all(won(v) for v in late.values()))


def analyze(folder, verify_library=True):
    meta = settings()
    final = read(folder/"complete.json")
    expected = {f"{i:02d}-{t}-{arm}.json.gz" for i in range(REPEATS) for t in TASKS for arm in ARMS}
    require(set(final["files"])==expected|{"session.json"}, "Receipt inventory")
    require({p.name for p in folder.glob("*.json.gz")}==expected, "Unexpected raw records")
    for name, digest in final["files"].items():
        require(sha(folder/name)==digest, "Changed evidence "+name)
    session = read(folder/"session.json")
    require(session["sources"]=={n:sha(HERE.parent/n) for n in SOURCE}, "Changed study files")
    require(session["signature"]==meta["signature"] and session["freeze"]==FROZEN,"Freeze mismatch")
    require(meta["utc"]<=session["utc"]<=final["utc"],"Wrong ordering")
    if verify_library:
        require(cutoff.native_available() and sha(Path(os.environ["SECONDLOOK_CUTOFF_LIB"]))==session["library"],
                "Supply the timed shared library or select --portable")
    prices = {t:a.development(t,meta["tasks"][t]) for t in TASKS}
    records = {t:{k:[] for k in ARMS} for t in TASKS}
    same = dict.fromkeys(TASKS,True)
    tables = set()
    when = session["utc"]
    rotation = {t:list(orders(t)) for t in TASKS}
    for i in range(REPEATS):
        for t in (TASKS if i%2==0 else TASKS[::-1]):
            group = {k:a.compressed(folder/f"{i:02d}-{t}-{k}.json.gz") for k in ARMS}
            same[t] &= transcript(group["legacy"])==transcript(group["margin"])
            for k in rotation[t][i]:
                r = group[k]
                require(when<=r["utc"]<=final["utc"], "Timing order")
                when = r["utc"]
                records[t][k].append(checks(r,group["full"],t,seed(t,i),k,
                                            meta["tasks"][t],prices[t],tables))
    results = {t:summarize(records[t],t,same[t]) for t in TASKS}
    return dict(tasks=results,distinct_tables=len(tables),entries=check_tables(tables),
                **{k+"_both":all(x[k] for x in results.values())
                   for k in ("systems","method","strongest","later","equivalent")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portable",action="store_true",help="Skip identity check of the native binary")
    p.add_argument("--folder",type=Path,default=HERE/"results")
    args = p.parse_args()
    print(json.dumps(analyze(args.folder,not args.portable),indent=2,sort_keys=True,allow_nan=False))
