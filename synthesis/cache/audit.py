"""Audit the one-time receipts and emit the paired campaign results as JSON.

Use --freeze-only to review the development records before measurement. No training
or device access. Decisions are reconstructed independently from observed bits,
with exact integer tails for the finite-population tests. Intervals resample whole
campaigns in pairs, retaining all starts within each sampled campaign.
"""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "priority"))
from analyze import bits, rate, read, replay, require, saving, sha

DEV, OUT = HERE/"development", HERE/"results"
N = 12288
TASKS = ("fashion", "kmnist")
ARMS = ("full", "late", "uniform", "votes", "union", "bet", "single", "margin")
BINARY = {"votes", "union", "bet"}
BILLED = ("packing_ns", "extraction_ns", "sorting_ns", "repack_ns")
COMPONENTS = BILLED + ("setup_ns", "training_ns", "validation_ns")
COSTS = COMPONENTS + ("tariff_ns", "elapsed_ns")
CAMPAIGNS = 16
STARTS = 8
GRID = list(range(40,177,4))


def compressed(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def verify(folder, manifest, names):
    sources = {"cache/campaign.py","cache/bet.py","cache/BET.md","cache/PROTOCOL.md",
               "priority/study.py","priority/search.py"}
    require(set(manifest["signature"]["files"])==sources, "Unexpected source inventory")
    require(set(manifest["files"]) == set(names) | {"session.json"}, "Bad receipt inventory")
    require(set(p.name for p in folder.glob("*.json.gz")) == set(names), "Unexpected logs")
    for name, expected in manifest["files"].items():
        require(sha(folder/name) == expected, "Changed log " + name)
    session = read(folder/"session.json")
    require(session["utc"]<=manifest["utc"], "Inverted time range")
    require(session["signature"] == manifest["signature"], "Session signature mismatch")
    for name, expected in session["signature"]["files"].items():
        require(sha(HERE.parent/name) == expected, "Changed source " + name)
    return session


def decode(record, binary):
    kind = np.int8 if binary else np.dtype("<f4")
    require(record["dtype"] == np.dtype(kind).str, "Wrong cache dtype")
    scores = np.frombuffer(bytes.fromhex(record["hex"]), dtype=kind)
    require(scores.size == N and np.isfinite(scores).all(), "Invalid cache")
    return scores


def validate_score(scores, errors, binary):
    if binary:
        require(np.array_equal(-scores, errors), "Wrong vote cache")
    else:
        # A tie at zero may be classified in either direction by argmax.
        require(np.all((scores == 0) | ((scores < 0) == errors)), "Inconsistent margin sign")


def ranks(cache):
    vectors = [(np.argsort(np.argsort(x,kind="stable")) if x.dtype.kind=="f" else x)
               for x in cache]
    ties = np.random.default_rng(115001).permutation(N)
    return np.lexsort((ties, np.sum(vectors,axis=0,dtype=np.int64)))


def layout(seed, count=0, rank=None):
    shuffled = np.random.default_rng(seed).permutation(N)
    if not count:
        return shuffled
    return np.r_[rank[:count],shuffled[np.argsort(rank)[shuffled] >= count]]


def union_rule(spec, cache):
    group = int(np.count_nonzero(np.any(np.stack(cache)<0,axis=0)))
    shift = (group//1024 - spec["census"]//1024)*1024
    lengths = [n+shift for n in spec["lengths"] if n+shift<N]
    if not lengths:
        return None
    return dict(spec,census=group,lengths=lengths,spends=spec["spends"][:len(lengths)])


def betting(err, pred, allowed, lengths):
    """Rebuild the seven capital processes for all logged observation times."""
    require(len(pred)==N and len(err)<=N, "Invalid prediction dimensions")
    err = err[:lengths[-1]]
    residual = err.astype(float)-pred[:len(err)]
    left = allowed-float(pred.sum())
    remaining = (left-np.r_[0.,np.cumsum(residual)[:-1]])/(N-np.arange(len(err)))
    impossible = (remaining < -1) | ((remaining == -1) & (residual > -1))
    active = (remaining > -1) & (remaining < 1)
    normalized = np.zeros(len(err))
    normalized[active] = ((residual[active]-remaining[active])/(1+remaining[active]))
    chunks = []
    for n in lengths:
        require(n<=len(err), "Missing bet observations")
        chunks.append(n-sum(chunks))
        if impossible[:n].any():
            return chunks,True
        logs = [float(np.log1p(b*normalized[:n]).sum()) for b in (.015,.03,.06,.12,.24,.48,.80)]
        if max(logs)>10 or sum(math.exp(v) for v in logs)/7 >= 100.000001:
            return chunks,True
    return chunks+[N-sum(chunks)],False


def row_audit(row, reference, start, budget, policy, ids, pred, through, tariff):
    elapsed = row["setup_ns"]
    require(elapsed>0 and row["checks"], "Missing setup or checks")
    hit = billed = None
    stats = Counter(setup_ns=elapsed)
    for i,q in enumerate(row["checks"]):
        step = start+4*i
        require(step==q["step"] and step<=176, "Unexpected check time")
        err = bits(q["errors"])
        if pred is not None:
            chunks, rejected = betting(err,pred,budget,policy["lengths"])
        else:
            chunks, rejected = replay(err,policy,budget)
        require((q["chunks"],q["rejected"])==(chunks,rejected) and len(err)==sum(chunks),
                "Decision does not reproduce")
        actual = reference[step]
        stats["disagreements"] += int(np.count_nonzero(err != actual[ids[:len(err)]]))
        stats["false_rejects"] += int(rejected and actual.sum()<=budget)
        require(min(q["train_ns"],q["check_ns"])>0, "Invalid timer")
        elapsed += q["train_ns"]+q["check_ns"]
        if hit is None:
            stats.update(training_ns=q["train_ns"],validation_ns=q["check_ns"],items=len(err),
                         rejections=int(rejected),chunks=len(chunks),
                         tariff_ns=sum(tariff[n] for n in chunks),checks=1)
            if not rejected and err.sum()<=budget:
                hit, billed = step,elapsed
    require(row["hit"]==hit and row["checks"][-1]["step"]==(176 if through else hit or 176),
            "Unreproducible stop")
    require(row["total_ns"]==elapsed and row["wall_ns"]==(billed or elapsed),
            "Inconsistent clocks")
    first = next((step for step,x in reference.items() if x.sum()<=budget),None)
    valid = hit is not None and reference[hit].sum()<=budget
    stats.update(verified=int(valid),strict=int(valid and hit==first),first_differences=int(hit!=first),
                 delayed=int(valid and hit>first),lost=int(first is not None and not valid),
                 delay_updates=hit-first if valid else 0,invalid_hits=int(hit is not None and not valid))
    return stats


def campaign_audit(record, full, settings, tariff, task, arm, base):
    require((record["task"],record["arm"],record["base"])==(task,arm,base), "Campaign mismatch")
    rows = record["rows"]
    require([v["seed"] for v in rows]==list(range(base,base+STARTS)), "Wrong seeds")
    require(all(record[k]>=0 for k in BILLED), "Negative cost")
    counts = Counter({k:record[k] for k in BILLED})
    counts["elapsed_ns"] = sum(counts.values())+sum(r["wall_ns"] for r in rows)
    require(record["elapsed_ns"]==counts["elapsed_ns"], "Unpaid cost")
    common = settings["rules"]
    budget = N-settings["target"]
    start = settings["late" if arm=="late" else "start"]
    screened = arm not in ("full","late")
    require((counts["packing_ns"]>0)==screened, "Packing clock mismatch")
    spec = common["uniform"] if screened else None
    order = layout(base+430000) if screened else np.arange(N)
    candidate = common.get(arm)
    cache = []
    uses = arm in ("bet","union") or (candidate and candidate["census"]>0)
    pred = None
    for i,row in enumerate(rows):
        if i==2:
            require(len(cache)==len(record["scores"]), "Extra cache data")
            independent = arm in ("votes","margin","single") and not candidate["census"]
            switch = bool(cache or (independent and candidate!=spec))
            require(record["switched"]==switch, "Switch does not reproduce")
            require((counts["extraction_ns"]>0)==bool(cache), "Extraction charge")
            require(all((counts[k]>0)==switch for k in ("sorting_ns","repack_ns")),
                    "Switch charge")
            if switch:
                spec = union_rule(candidate,cache) if arm=="union" else candidate
                order = (layout(base+540000,spec["census"],ranks(cache) if cache else None)
                         if spec is not None else np.arange(N))
                if arm=="bet":
                    pred = -np.mean(cache,axis=0)[order]
                counts["switches"] = 1
        ref = {q["step"]:bits(q["errors"]) for q in full["rows"][i]["checks"]}
        summary = row_audit(row,ref,start,budget,spec,order,pred,arm=="full",tariff)
        counts.update(summary)
        if i<2:
            counts["anchor_wall_ns"] += row["wall_ns"]
            counts["anchor_hits"] += summary["verified"]
            if uses and row["hit"] is not None:
                require(len(cache)<len(record["scores"]), "Missing cache vector")
                x = decode(record["scores"][len(cache)],arm in BINARY)
                actual = np.empty(N,dtype=np.uint8)
                actual[order] = bits(row["checks"][-1]["errors"])
                validate_score(x,actual,arm in BINARY)
                cache.append(x)
    require(counts["elapsed_ns"]==sum(counts[k] for k in COMPONENTS),
            "Paid items fail to reconstruct total")
    counts["cache_entries"] = len(cache)
    return counts


def development(task, settings, verify_policies=False):
    """Recover the split, late-start choice, rates and all arm forecasts."""
    dev = compressed(DEV/f"{task}.json.gz")
    rows = dev["rows"]
    require([r["seed"] for r in rows]==list(range(93500,93514)), "Wrong development seeds")
    raw = {int(n):v for n,v in dev["prices"].items()}
    require(set(raw)==set(range(1024,N+1,1024)) and
            all(len(v)==12 and min(v)>0 for v in raw.values()), "Invalid prices")
    prices = {n:float(np.mean(v)) for n,v in raw.items()}
    for r in rows:
        ref = {q["step"]:bits(q["errors"]) for q in r["checks"]}
        row_audit(r,ref,GRID[0],0,None,np.arange(N),None,True,prices)
    errors = np.array([[bits(q["errors"]) for q in r["checks"]] for r in rows])
    counts = N-errors.sum(axis=2,dtype=int)
    target = int(np.median(counts[:,GRID.index(120)]))
    passing = counts>=target
    first = np.flatnonzero(passing.any(axis=1))[:2].tolist()
    core = [i for i in range(len(rows)) if i not in first]
    start = max(0,int(np.flatnonzero(passing.any(axis=0))[0])-1)
    require(len(first)==2 and settings["anchors"]==[rows[i]["seed"] for i in first] and
            target==settings["target"] and GRID[start]==settings["start"], "Bad split or target")
    anchors = [errors[i,passing[i].argmax()] for i in first]
    margins = [decode(v,False) for v in dev["margins"]]
    for vector,err in zip(margins,anchors,strict=True):
        validate_score(vector,err,False)

    def delayed(j):
        hits = train = validation = 0
        kept = []
        for i in core:
            train += rows[i]["setup_ns"]
            for k,q in enumerate(rows[i]["checks"]):
                train += q["train_ns"]
                if k<j:
                    continue
                kept.append(errors[i,k])
                validation += q["check_ns"]
                if passing[i,k]:
                    hits += 1
                    break
        return hits,train,validation,kept

    candidates = {}
    for j in range(start,len(GRID)):
        h,t,v,k = delayed(j)
        if h:
            candidates[j] = (t+v)/h
    late = min(candidates,key=candidates.get)
    require(settings["late"]==GRID[late], "Bad late start")
    h,t,_,k = delayed(late)
    est = {"late": (t+len(k)*prices[N])/h}
    hits,training,_,traces = delayed(start)
    require((hits,len(traces))==(settings["hits"],settings["checks"]), "Wrong common-grid cohort")
    est["full"] = (training+len(traces)*prices[N])/hits
    rules = settings["rules"]
    require(set(rules)==set(ARMS[2:]) and set(settings["predicted_ns"])==set(ARMS),
            "Missing selected policy or forecast")
    require(settings["development_ns"]>0 and 0<=target<=N, "Invalid development")
    for arm,spec in rules.items():
        lengths = spec["lengths"]
        require(0<=spec["census"]<N and 1<=len(lengths)<=3 and
                sorted(set(lengths))==lengths and
                all(spec["census"]<n<N and n%1024==0 for n in lengths), "Invalid look grid")
        require(arm!="single" or len(lengths)==1, "Single rule has multiple looks")
        if arm in ("uniform","bet"):
            require(spec["census"]==0, "Nonuniform rule")
        if arm=="bet":
            require(spec["kind"]=="bet", "Not a betting rule")
        else:
            require(len(spec["spends"])==len(lengths) and sum(spec["spends"])==10 and
                    min(spec["spends"])>0, "Invalid risk split")

    packing = settings["material_ns"]
    require(set(packing)==set(rules) and all(len(v)==4 and min(v)>0 for v in packing.values()),
            "Bad preparation times")
    for arm,spec in rules.items():
        if verify_policies:
            selected_price(arm,spec,anchors,margins,target,traces,prices)
        setup = float(np.mean(packing["uniform"]))
        if spec!=rules["uniform"]:
            setup += float(np.mean(packing[arm]))
        unit = (2*rules["uniform"]["predicted_ns"]+6*spec["predicted_ns"])/STARTS
        est[arm] = (training+len(traces)*unit+len(core)*setup/STARTS)/hits
    for arm,v in est.items():
        require(math.isclose(v,settings["predicted_ns"][arm],rel_tol=1e-10), "Forecast differs")
    return prices


def selected_price(arm, spec, anchors, margins, target, traces, prices):
    """Optional scalar check of the selected policies, not a repeat of fitting."""
    narrow = np.stack(anchors).astype(np.int8)
    rank = ranks(-narrow if arm in BINARY else margins)
    if arm=="union":
        require(np.count_nonzero(narrow.any(axis=0))==spec["census"], "Wrong development union")
    rng = np.random.default_rng(89114)
    cost = 0.
    items = 0
    for _ in range(32):
        perm = rng.permutation(N)
        a = spec["census"]
        ids = np.r_[rank[:a],perm[np.argsort(rank)[perm]>=a]]
        pred = narrow.mean(axis=0)[ids] if arm=="bet" else None
        for err in traces:
            if pred is None:
                chunks,rejected = replay(err[ids],spec,N-target)
            else:
                chunks,rejected = betting(err[ids],pred,N-target,spec["lengths"])
            if rejected and int(err.sum())<=N-target:
                chunks.append(N-sum(chunks))
            cost += sum(prices[n] for n in chunks)
            items += sum(chunks)
    size = 32*len(traces)
    require(math.isclose(cost/size,spec["predicted_ns"],rel_tol=1e-9)
            and items/size==spec["predicted_images"], "Fitted score differs for "+arm)


def contrast(primary, other, samples):
    """Savings in a ratio of totals, with campaigns as the sampling unit."""
    a,h = primary
    b,k = other
    na = h[samples].sum(axis=1)
    nb = k[samples].sum(axis=1)
    ok = (na>0) & (nb>0)
    x = a[samples].sum(axis=1)[ok]/na[ok]
    y = b[samples].sum(axis=1)[ok]/nb[ok]
    ci = np.quantile(100*(1-x/y),[.0125,.9875]).tolist() if ok.any() else [None,None]
    halves = [saving(rate(a[s],h[s]),rate(b[s],k[s]))
              for s in (slice(8),slice(8,None))]
    return dict(percent=saving(rate(a,h),rate(b,k)),ci975=ci,
                undefined=int((~ok).sum()),halves=halves)


def duplicates(plan):
    def identity(arm):
        if arm in ("full","late"):
            return ("full",plan["late" if arm=="late" else "start"])
        rule = plan["rules"][arm]
        use = arm if arm in ("union","bet") else (
            "uniform" if not rule["census"] else "votes" if arm=="votes" else "margin")
        return use,rule
    return [[a,b] for i,a in enumerate(ARMS) for b in ARMS[i+1:] if identity(a)==identity(b)]


def outcome(arms, comparisons, same):
    def win(arm):
        c = comparisons[arm]
        return (c["percent"] is not None and c["percent"]>=3 and
                c["ci975"][0] is not None and c["ci975"][0]>0)
    clean = all(not v["disagreements"] and not v["first_differences"]
                for a,v in arms.items() if a!="late")
    primary = clean and arms["full"]["verified"]>=96 and win("uniform") and win("full")
    complete = primary and all(win(a) for a in ARMS[:-1])
    return dict(pass_gate=primary,pass_complete=complete,
                distinct_gate=primary and ["uniform","margin"] not in same,
                distinct_complete=complete and not any("margin" in pair for pair in same))


def summarize(task, plan, logs):
    arms, vectors = {},{}
    same = duplicates(plan)
    require(set(logs)==set(ARMS), "Missing arm")
    for arm,series in logs.items():
        require(len(series)==CAMPAIGNS, "Missing campaign")
        totals = sum(series,Counter())
        wall = np.array([c["elapsed_ns"] for c in series])
        hits = np.array([c["verified"] for c in series])
        strict = np.array([c["strict"] for c in series])
        vectors[arm] = (wall,hits,strict)
        ms = rate(wall/1e6,hits)
        strict_ms = rate(wall/1e6,strict)
        components = {k[:-3]:totals[k]/(1e6*STARTS*CAMPAIGNS) for k in COSTS}
        keys = ("verified","strict","checks","items","disagreements","first_differences",
                "false_rejects","delayed","lost","delay_updates","invalid_hits","switches",
                "cache_entries","anchor_hits","chunks","rejections")
        starts = CAMPAIGNS*STARTS
        arms[arm] = dict(starts=starts,ms_per_hit=ms,strict_ms_per_hit=strict_ms,
                         elapsed_ns=totals["elapsed_ns"],items_per_hit=rate(totals["items"],hits),
                         forecast_ms=plan["predicted_ns"][arm]/1e6,
                         per_start_ms=components,anchor_ms=totals["anchor_wall_ns"]/(CAMPAIGNS*2e6),
                         **{k:totals[k] for k in keys})
    rng = np.random.default_rng(913001+TASKS.index(task))
    samples = rng.integers(CAMPAIGNS,size=(20000,CAMPAIGNS))
    def contribution(arm,key):
        return arms[arm]["per_start_ms"][key]*arms[arm]["starts"]/arms[arm]["verified"]

    comparisons = {}
    primary = vectors["margin"]
    for a in ARMS[:-1]:
        base = vectors[a]
        c = contrast(primary[:2],base[:2],samples)
        c["strict"] = contrast(primary[::2],base[::2],samples)
        c["forecast_pct"] = saving(arms["margin"]["forecast_ms"],arms[a]["forecast_ms"])
        c["error_points"] = c["percent"]-c["forecast_pct"] if c["percent"] is not None else None
        c["items_pct"] = saving(arms["margin"]["items"],arms[a]["items"])
        # Positive values are milliseconds saved by the primary arm. Divide each
        # component by its own observed verified count before differencing.
        c["component_savings_ms_per_hit"] = None
        c["items_per_hit_pct"] = saving(arms["margin"]["items_per_hit"],arms[a]["items_per_hit"])
        c["tariff_ms_per_hit_saved"] = None
        if c["percent"] is not None:
            c["component_savings_ms_per_hit"] = {
                k[:-3]:contribution(a,k[:-3])-contribution("margin",k[:-3]) for k in COMPONENTS}
            c["tariff_ms_per_hit_saved"] = contribution(a,"tariff")-contribution("margin","tariff")
        comparisons[a] = c
    return dict(arms=arms,primary_vs=comparisons,identical=same,
                development_ms=plan["development_ns"]/1e6,
                **outcome(arms,comparisons,same))


def rotation(task):
    g = np.random.default_rng(92321+TASKS.index(task))
    for _ in range(2):
        perm = g.permutation(ARMS)
        for k in g.permutation(len(ARMS)):
            yield np.roll(perm,k).tolist()


def analyze(freeze_only=False, verify_policies=False):
    freeze = read(DEV/"freeze.json")
    dev = verify(DEV,freeze,{t+".json.gz" for t in TASKS})
    require(dev["phase"]=="develop" and dev["anchor"] is None, "Unexpected development phase")
    plan = freeze["tasks"]
    require(set(plan)==set(TASKS), "Missing study task")
    prices = {t:development(t,plan[t],verify_policies) for t in TASKS}
    if freeze_only:
        return {t:plan[t]["predicted_ns"] for t in TASKS}
    final = read(OUT/"complete.json")
    names = {f"{b:02d}-{t}-{a}.json.gz" for b in range(CAMPAIGNS) for t in TASKS for a in ARMS}
    session = verify(OUT,final,names)
    require(session["utc"]>=freeze["utc"] and not final["tasks"], "Invalid phase order")
    require(session["phase"]=="evaluate" and session["anchor"]==sha(DEV/"freeze.json")
            and session["signature"]==freeze["signature"], "Incorrect freeze")
    records = {t:{a:[] for a in ARMS} for t in TASKS}
    orders = {t:list(rotation(t)) for t in TASKS}
    timestamp = session["utc"]
    for b in range(CAMPAIGNS):
        for task in (TASKS if b%2==0 else TASKS[::-1]):
            base = 96000+TASKS.index(task)*1000+b*10
            group = {a:compressed(OUT/f"{b:02d}-{task}-{a}.json.gz") for a in ARMS}
            for arm in orders[task][b]:
                row = group[arm]
                require(timestamp<=row["utc"]<=final["utc"], "Unexpected campaign order")
                timestamp = row["utc"]
                c = campaign_audit(row,group["full"],plan[task],prices[task],task,arm,base)
                records[task][arm].append(c)
    tasks = {t:summarize(t,plan[t],records[t]) for t in TASKS}
    return dict(tasks=tasks,**{k+"_both":all(v[k] for v in tasks.values())
                               for k in ("pass_gate","pass_complete","distinct_gate","distinct_complete")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only",action="store_true",help="Validate only development and forecasts")
    parser.add_argument("--verify",action="store_true",help="Also recompute the finalist policy scores")
    args = parser.parse_args()
    print(json.dumps(analyze(args.freeze_only,args.verify),sort_keys=True,indent=2,allow_nan=False))
