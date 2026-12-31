"""Read-only analysis for the locked CPU experiment. Run with no arguments.

Intervals resample starts jointly. Zero-hit bootstrap replicates are counted
and omitted from ratio estimates. Hits require agreement with the complete
panel at that step. Any first-hit mismatch independently fails the gate.
Later starts subtract omitted checks from complete path segment sums,
ignoring timer gaps. They are counterfactuals, not new timing observations.
"""
import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = HERE / "development"
OUT = HERE / "results"
N = 12288
ARMS = ("full", "one", "multi", "priority_one", "priority_multi")
PRIMARY = ARMS[-1]
TASKS = ("digits", "fashion")
SEEDS = range(82100, 82120)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bits(encoded):
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded), np.uint8))


def rank_ids(rank):
    votes = [bits(v) for v in rank["errors"]]
    require(np.shape(votes) == (4, N), "Invalid auxiliary panel")
    ties = np.random.default_rng(115001).permutation(N)
    return np.lexsort((ties, -np.sum(votes, axis=0, dtype=int)))


def ordering(rank, seed, count):
    all_ids = np.random.default_rng(201841 + seed).permutation(N)
    return np.r_[rank[:count], all_ids[np.argsort(rank)[all_ids] >= count]]


@lru_cache(maxsize=10000)
def reject(M, K, n, x, spend):
    """Direct integer tail summation, independent of search.cutoffs."""
    if K < 0 or x > K:
        return True
    if x <= max(0, n + K - M):
        return False
    term = math.comb(n, x) * math.comb(M - n, K - x)
    threshold = spend * math.comb(M, K)
    total = term
    while x < min(n, K) and 1000 * total <= threshold:
        term = term * (n-x) * (K-x) // ((x+1) * (M-n-K+x+1))
        total += term
        x += 1
    return 1000 * total <= threshold


def replay(err, spec, allowed):
    if spec is None:
        return [N], False
    a = spec["census"]
    M = N-a
    K = min(M, allowed-int(err[:a].sum()))
    chunks, left = [], 0
    for size, spend in zip(spec["lengths"], spec["spends"], strict=True):
        require(size <= len(err), "Missing evaluated prefix")
        chunks.append(size-left)
        left = size
        x = int(err[a:size].sum())
        if reject(M, K, size-a, x, spend):
            return chunks, True
        if spec["abandon"] and x*M <= K*(size-a):
            break
    return chunks+[N-left], False


def audit(row, reference, plan, rank, prices):
    spec = plan["policy"].get(row["arm"])
    allowed = N-plan["target"]
    ids = ordering(rank, row["seed"], spec["census"]) if spec else np.arange(N)
    mismatches = false_rejects = 0
    hit = None
    end = None
    total = row["setup_ns"]
    require(total > 0, "Missing setup")
    for i, check in enumerate(row["checks"]):
        step = check["step"]
        require(step == plan["start"]+16*i and step <= 480, "Bad grid")
        err = bits(check["errors"])
        chunks, rejected = replay(err, spec, allowed)
        require((chunks, rejected) == (check["lengths"], check["rejected"])
                and sum(chunks) == len(err), "Unreproducible decision")
        truth = reference[step]
        mismatches += int(np.count_nonzero(truth[ids[:len(err)]] != err))
        if rejected and truth.sum() <= allowed:
            false_rejects += 1
        require(min(check["train_ns"], check["check_ns"]) > 0, "Invalid timer")
        total += check["train_ns"]+check["check_ns"]
        if hit is None and not rejected and err.sum() <= allowed:
            hit, end = step, total
    require(row["hit"] == hit and row["checks"][-1]["step"] ==
            (480 if spec is None else hit or 480), "Invalid stop")
    require((end or total) <= row["wall_ns"] <= row["through_ns"] and
            total <= row["through_ns"], "Inconsistent clocks")
    billed = [q for q in row["checks"] if q["step"] <= (hit or 480)]
    return dict(wall=row["wall_ns"], setup=row["setup_ns"],
                train=sum(q["train_ns"] for q in billed),
                check=sum(q["check_ns"] for q in billed),
                tariff=sum(prices[n] for q in billed for n in q["lengths"]),
                images=sum(sum(q["lengths"]) for q in billed),
                checks=len(billed), mismatches=mismatches, false_rejects=false_rejects,
                verified=int(hit is not None and reference[hit].sum() <= allowed))


def rate(wall, hits):
    return float(np.sum(wall) / np.sum(hits)) if np.sum(hits) else None


def saving(a, b):
    return 100*(1-a/b) if a is not None and b else None


def contrast(first, other, indices):
    a, h = first
    b, k = other
    na, nb = h[indices].sum(axis=1), k[indices].sum(axis=1)
    valid = (na > 0) & (nb > 0)
    x = a[indices].sum(axis=1)[valid] / na[valid]
    y = b[indices].sum(axis=1)[valid] / nb[valid]
    intervals = (np.quantile(100*(1-x/y), [.0125, .9875]).tolist()
                 if valid.any() else [None, None])
    halves = [saving(rate(a[s], h[s]), rate(b[s], k[s]))
              for s in (slice(10), slice(10, None))]
    return dict(percent=saving(rate(a, h), rate(b, k)), ci975=intervals,
                undefined=int((~valid).sum()), halves=halves)


def delays(full, plan):
    result = {}
    for start in range(plan["start"], 481, 16):
        elapsed = lost = later = lag = hits = 0
        for row in full:
            elapsed += row["setup_ns"]
            for q in row["checks"]:
                elapsed += q["train_ns"]
                if q["step"] < start:
                    continue
                elapsed += q["check_ns"]
                if bits(q["errors"]).sum() <= N-plan["target"]:
                    hits += 1
                    lag += q["step"]-row["hit"]
                    later += int(q["step"] != row["hit"])
                    break
            else:
                lost += int(row["hit"] is not None)
        result[start] = dict(ms_per_hit=elapsed/(hits*1e6) if hits else None,
                             lost=lost, delayed=later, total_delay_updates=lag)
    return result


def order(task):
    rng = np.random.default_rng(991481+TASKS.index(task))
    for _ in range(4):
        arms = rng.permutation(ARMS)
        for shift in rng.permutation(5):
            yield np.roll(arms, shift).tolist()


def summarize(task, rows, plan):
    rank = read(OUT/f"{task}-rank.json")
    ids = rank_ids(rank)
    prices = read(DEV/f"{task}-prices.json")
    require(set(map(int, prices)) == set(range(1024, N+1, 1024)) and
            all(len(v) == 12 and min(v)>0 for v in prices.values()), "Bad tariffs")
    prices = {int(n): float(np.mean(v)) for n, v in prices.items()}
    full = [rows[s, task, "full"] for s in SEEDS]
    ref = [{q["step"]:bits(q["errors"]) for q in r["checks"]} for r in full]
    metrics, paired = {}, {}
    for arm in ARMS:
        attempts = [rows[s, task, arm] for s in SEEDS]
        stats = [audit(r, truth, plan, ids, prices)
                 for r, truth in zip(attempts, ref)]
        totals = {k: sum(v[k] for v in stats) for k in stats[0]}
        wall = np.array([v["wall"] for v in stats])
        h = np.array([v["verified"] for v in stats])
        paired[arm] = wall, h
        interval = rate(wall, h)
        forecast = plan["forecast_ns_per_hit"][arm]
        metrics[arm] = dict(
            ms_per_hit=interval/1e6 if interval else None, forecast_ms=forecast/1e6,
            forecast_pct=plan["forecast_saving"][arm],
            saved_pct=saving(interval, rate(*paired["full"])),
            misses_vs_full=sum(r["hit"] != f["hit"] for r,f in zip(attempts, full)),
            per_start_ms={k: totals[k]/(len(stats)*1e6)
                          for k in ("wall", "setup", "train", "check", "tariff")},
            **{k:totals[k] for k in ("images", "checks", "mismatches",
                                    "false_rejects", "verified")})
    indices = np.random.default_rng(626211+TASKS.index(task)).integers(20, size=(20000,20))
    comparisons = {a:contrast(paired[PRIMARY], paired[a], indices) for a in ARMS[:-1]}
    auxiliary = rank["training_ns"]+rank["rank_ns"]
    for a in ("full","one","multi"):
        delta = float(np.mean(paired[a][0]-paired[PRIMARY][0]))
        comparisons[a]["starts_to_repay_at_observed_mean"] = (
            math.floor(auxiliary / delta)+1 if delta > 0 else None)
        comparisons[a]["pct_charging_aux_once"] = saving(
            rate(paired[PRIMARY][0]+auxiliary/20, paired[PRIMARY][1]), rate(*paired[a]))
    success = (metrics["full"]["verified"] >= 12 and
               all(not m["misses_vs_full"] and not m["mismatches"]
                   for m in metrics.values()) and
               all(comparisons[a]["percent"] >= 3 and comparisons[a]["ci975"][0] > 0
                   for a in ("full", "multi")))
    same = [[a,b] for i,a in enumerate(ARMS[1:],1) for b in ARMS[i+1:]
            if plan["policy"][a] == plan["policy"][b]]
    return dict(pass_gate=success, identical=same, arms=metrics,
                primary_vs=comparisons, later_full=delays(full,plan),
                auxiliary_ms={k:rank[k]/1e6 for k in ("training_ns","rank_ns")})


def audit_forecast(task, plan):
    """Optional scalar replay of each frozen finalist, without refitting."""
    rank = rank_ids(read(DEV/f"{task}-rank.json"))
    prices = {int(k): float(np.mean(v)) for k,v in read(DEV/f"{task}-prices.json").items()}
    rows = [json.loads(s) for s in (DEV/f"{task}-dev.jsonl").read_text().splitlines()]
    require([r["seed"] for r in rows] == list(range(81100,81112)) and
            all(r["task"] == task and [q["step"] for q in r["checks"]] ==
                list(range(80,481,16)) for r in rows), "Development identities")
    counts = [[N-int(bits(q["errors"]).sum()) for q in r["checks"]] for r in rows]
    target = int(np.median([v[15] for v in counts]))
    first = min(j for v in counts for j,c in enumerate(v) if c >= target)
    start = max(0,first-1)
    require(target == plan["target"] and plan["start"] == 80+16*start,
            "Target or grid changed")
    train, hits, traces = 0, 0, []
    for r, v in zip(rows, counts):
        train += r["setup_ns"]
        for i,q in enumerate(r["checks"]):
            train += q["train_ns"]
            if i >= start:
                traces.append((bits(q["errors"]), v[i] >= target))
                if v[i] >= target:
                    hits += 1
                    break
    require(hits == plan["hits"] and len(traces) == plan["checks"], "Development hits")
    for arm in ARMS:
        pred = prices[N]
        if arm != "full":
            spec = plan["policy"][arm]
            a = spec["census"]
            require(a in (0,256,512,1024,1536,2048,3072,4096) and
                    (arm.startswith("priority") or a == 0) and
                    len(spec["lengths"]) <= (1 if arm.endswith("one") else 3) and
                    a < spec["lengths"][0] and spec["lengths"] == sorted(set(spec["lengths"]))
                    and all(n in prices and n < N for n in spec["lengths"])
                    and sum(spec["spends"]) == 10 and min(spec["spends"]) >= 1,
                    "Invalid finalist")
            rng = np.random.default_rng(195501)
            cost, images = 0., 0
            complement = np.argsort(rank) >= a
            for _ in range(32):
                shuffled = rng.permutation(N)
                ids = np.r_[rank[:a],shuffled[complement[shuffled]]]
                for err, passed in traces:
                    chunks, rejected = replay(err[ids], spec, N-target)
                    if rejected and passed:
                        chunks.append(N-sum(chunks))
                    cost += sum(prices[n] for n in chunks)
                    images += sum(chunks)
            pred = cost/(32*len(traces))
            require(math.isclose(pred, spec["predicted_ns"], rel_tol=1.e-10)
                    and images/(32*len(traces)) == spec["predicted_images"],
                    "Finalist cost disagrees")
        forecast = (train+len(traces)*pred)/hits
        require(math.isclose(forecast, plan["forecast_ns_per_hit"][arm], rel_tol=1.e-10)
                and math.isclose(saving(forecast,plan["forecast_ns_per_hit"]["full"]),
                                 plan["forecast_saving"][arm], abs_tol=1.e-8),
                "Incorrect frozen forecast")


def analyze(verify_forecast=False):
    plan, run = read(DEV/"freeze.json"), read(OUT/"session.json")
    require(run["phase"] == "measure" and run["anchor"] == sha(DEV/"freeze.json")
            and run["signature"] == plan["signature"], "Incorrect freeze")
    for folder, files in ((DEV, plan["inputs"]), (HERE, plan["signature"]["files"])):
        for name, expected in files.items():
            require(sha(folder/name) == expected, "Changed input "+name)
    path = OUT/"attempts.jsonl"
    require(read(OUT/"done.json")["log_sha256"] == sha(path), "Damaged log")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    orders = {t: list(order(t)) for t in TASKS}
    keys = [(s,t,a) for i,s in enumerate(SEEDS)
            for t in (TASKS if i%2 == 0 else TASKS[::-1]) for a in orders[t][i]]
    require(keys == [(r["seed"],r["task"],r["arm"]) for r in rows], "Order mismatch")
    records = dict(zip(keys,rows))
    if verify_forecast:
        for task in TASKS:
            audit_forecast(task, plan["tasks"][task])
    reports = {t:summarize(t,records,plan["tasks"][t]) for t in TASKS}
    return dict(pass_both=all(v["pass_gate"] for v in reports.values()), tasks=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-forecast", action="store_true",
                        help="Also replay the four selected policies on development checks")
    print(json.dumps(analyze(parser.parse_args().audit_forecast), sort_keys=True, indent=2, allow_nan=False))
