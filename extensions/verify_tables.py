"""Independent wave audit using only saved records, Python and NumPy.

Usage: python3 extensions/verify_tables.py extensions/results/wave-0
The audit treats forest actions as observations. It does not evaluate a model.
"""
import argparse
import csv
import json
import math
from itertools import combinations_with_replacement, product
from pathlib import Path
from statistics import NormalDist, median

import numpy as np

CELLS = ["_".join(c) for c in product(("digits", "fashion"), ("resmlp", "conv"), ("sgd", "adamw"))]
METHODS = ("Fixed", "Progress", "MissCheap", "MissRich", "TimeCheap", "TimeRich", "TimeControl")
PAID = {"MissRich", "TimeRich", "TimeControl"}
REFS = ("Fixed", "TimeCheap", "TimeControl", "MissRich")
B, ALPHA = 20_000, .05/32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(row, **expected):
    for name, value in expected.items():
        raw = row[name]
        ok = raw == "" if value is None else (
            raw != "" and math.isclose(float(raw), value, rel_tol=1e-12, abs_tol=1e-10))
        require(ok, f"Expected {name}={value}, got {raw} in {row}")


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        require(key not in result, f"Duplicate key {key}")
        result[key] = row
    return result


def table(directory, name, *fields):
    with (directory / (name+".csv")).open(newline="") as file:
        return index(csv.DictReader(file), *fields)


def divide(x, y):
    return x/y if x is not None and y else None


def change(a, b):
    ratio = divide(a, b)
    return None if ratio is None else 100*(ratio-1)


def probability(cost, win):
    """Convolve the failure mass k times with a final success, up to cost 160."""
    fail = np.bincount(cost[~win])/len(cost)
    success = np.bincount(cost[win])/len(cost)
    total = 0.
    require(not len(fail) or fail[0] == 0, "Zero-work failure")
    while success.any():
        total += success.sum()
        if not fail.any():
            break
        success = np.convolve(success, fail)[:161]
    return total


def observations(base, raw, ci, split, wave, n):
    rows = []
    for j in range(n):
        r = raw.pop((*base, str(j)))
        seed = 400000000 + 1000000*wave + 100000*(3+int(split=="shift")) + 10000*ci+j
        require(r["seed"] == seed and r["device"] == "cpu" and r["method"] == "Record"
                and not r["warning"] and r["scale"] == (.5 if split=="shift" else 1.), f"Bad start {seed}")
        scores = r["accuracy"]
        first = next((5*k for k,a in enumerate(scores) if a >= r["target"]), None)
        stop = 80 if first is None else first
        require(all(0 <= a <= 1 for a in scores) and stop <= 80 and len(scores)*5 == stop+5
                and r["stop"] == stop and r["hit"] == first and r["peak"] == max(scores),
                f"Bad monitoring trace {seed}")
        held = r["secondary"]
        require((held is None if first is None else held is not None and 0 <= held <= 1),
                f"Bad secondary value {seed}")
        for key, width in (("cheap",24), ("extra",4), ("control",4)):
            require(len(r[key]) == (width if stop > 10 else 0) and all(map(math.isfinite, r[key])),
                    f"Bad {key} visibility {seed}")
        if stop > 10:
            require(r["cheap"][1:12:5] == scores[:3], f"Bad prefix features {seed}")
        rows.append(r)
    return rows


def policy_choice(lock, cell, forest, method):
    key = "gradient_control" if method == "TimeControl" else "main"
    rule = "TimeRich" if method == "TimeControl" else method
    spec = lock["policy"][cell][str(forest)][key]
    choice = spec["choices"][rule]
    require(spec["t"] == 10 and spec["deadline"] == 80 and spec["h"] == 4
            and choice["cutoff"] in range(15,81,5), f"Unexpected rule grid {cell} {method}")
    return choice


def audit_method(key, rows, decisions, summary, lock):
    cell, split, _, method = key
    choice = policy_choice(lock, cell, 0, method)
    cutoff = choice["cutoff"]
    costs, wins, selected = [], [], []
    warned = foregone = early = 0
    for j, raw in enumerate(rows):
        row = decisions.pop((*key, str(j)))
        hit = raw["hit"]
        plan = int(row["planned"])
        prior = hit is not None and hit <= 10
        early += prior
        if prior:
            allowed = (hit,)
        elif method == "Fixed" or choice["fallback"]:
            allowed = (cutoff,)
        elif method == "Progress":
            allowed = (10 if raw["accuracy"][2] < choice["threshold"] else cutoff,)
        else:
            allowed = (10, cutoff)
        require(plan in allowed, f"Invalid action {key} {j}")
        warning = not prior and plan == 10
        solve = hit is not None and hit <= plan
        work = hit if solve else plan
        fee = 4 if not prior and method in PAID else 0
        lost = warning and hit is not None
        check(row, seed=raw["seed"], hit=hit, stop=work, success=int(solve), warning=int(warning),
              foregone=int(lost), surcharge=fee, cost=work+fee,
              secondary=raw["secondary"] if solve else None)
        if solve:
            selected.append(raw["secondary"])
        warned += warning
        foregone += lost
        costs.append(work+fee)
        wins.append(solve)

    cost, win = np.array(costs), np.array(wins)
    n, solved = len(costs), len(selected)
    common = dict(n=n, measured_rate=(n-early)/n if method in PAID else 0.)
    stats = dict(solves=solved, success_rate=solved/n, warnings=warned, foregone=foregone,
                 secondary=divide(sum(selected), solved), spend=sum(costs), cost=divide(sum(costs), solved),
                 zero_hit_upper95=None if solved else 1-.05**(1/n), p_solve_160=probability(cost, win))
    check(summary.pop(key), **common, **stats, cutoff=cutoff)
    # Only seed zero has per-attempt decisions. Check identities for sensitivity fits.
    for seed in (1, 2):
        other = summary.pop((cell, split, str(seed), method))
        check(other, **common, cutoff=policy_choice(lock, cell, seed, method)["cutoff"])
        if method in ("Fixed", "Progress"):
            check(other, **stats)
        else:
            s = int(other["solves"])
            require(early <= s <= n and 0 <= int(other["foregone"]) <= int(other["warnings"]) <= n-s,
                    f"Bad sensitivity counts {key}")
            check(other, success_rate=s/n, cost=divide(float(other["spend"]), s),
                  zero_hit_upper95=None if s else 1-.05**(1/n))
    return cost, win, cutoff


def bootstrap(data, seed):
    """Shared start multiplicities times the matrix of charged costs and solves."""
    matrix = np.column_stack([x for m in ("TimeRich", *REFS) for x in data[m][:2]])
    n = len(matrix)
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in REFS}
    for start in range(0, B, 500):
        size = min(B-start, 500)
        samples = rng.choice(n, (size,n)) + n*np.arange(size)[:,None]
        weights = np.bincount(samples.ravel(), minlength=size*n).reshape(size,n)
        totals = weights @ matrix
        spend, wins = totals[:, :2].T
        for j, ref in enumerate(REFS, 1):
            cost, solved = totals[:, 2*j:2*j+2].T
            ok = (wins > 0) & (cost > 0) & (solved > 0)
            draws[ref].extend((100*(spend*solved-cost*wins))[ok]/(cost*wins)[ok])
    return draws


def contrasts(key, data, saved, ci):
    primary = key[1] == "test"
    draws = bootstrap(data, 91200+ci) if primary else {}
    a, u, _ = data["TimeRich"]
    matched, upper = [], []
    for ref in REFS:
        row = saved.pop((*key, ref))
        b, v, _ = data[ref]
        pct = change(divide(a.sum(), u.sum()), divide(b.sum(), v.sum()))
        if ref == "TimeCheap":
            practical = pct is not None and pct <= -15
        values = draws.get(ref, [])
        lo = hi = sd = mde = None
        if primary and len(values) == B:
            lo, hi = np.percentile(values, [50*ALPHA, 100-50*ALPHA])
        if primary and min(a.sum(), u.sum(), b.sum(), v.sum()) > 0:
            influence = len(a)*(a/a.sum() - u/u.sum() - b/b.sum() + v/v.sum())
            sd = np.std(influence, ddof=1)
            z = NormalDist().inv_cdf(1-ALPHA/2) + NormalDist().inv_cdf(.8)
            mde = 100 * (1-math.exp(-z*sd/math.sqrt(len(a))))
        check(row, pct=pct, low=lo, high=hi, n_boot=B if primary else 0, valid_boot=len(values),
              influence_sd=sd, mde_pct=mde)
        matched.append(row)
        upper.append(hi is not None and hi < 0)
    for row in matched:
        check(row, incremental_cell=int(all(upper)) if primary else None,
              qualifying_cell=int(all(upper) and practical) if primary else None)


def fallback(data, row, seed):
    a, u, ca = data["Fixed"]
    b, v, cb = data["TimeRich"]
    gamma = max(14/11, (cb+4)/ca)
    w = .25/gamma
    p = w/(1+w)
    work = (1-p)*a.mean() + p*b.mean()
    rate = (1-p)*u.mean() + p*v.mean()
    ref, mix = divide(a.sum(), u.sum()), divide(work, rate)
    ratio = divide(mix, ref)
    require(ratio is None or ratio <= 1.25 + 1e-12, "Mixture violates bound")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(a), 100000)
    pick = rng.random(100000) < p
    spend = a[idx[~pick]].sum() + b[idx[pick]].sum()
    solved = u[idx[~pick]].sum() + v[idx[pick]].sum()
    mc = divide(spend, solved)
    se = None
    if rate:
        moment = (1-p)*np.mean((a-mix*u)**2) + p*np.mean((b-mix*v)**2)
        se = math.sqrt(moment/100000)/rate
    check(row, n=len(a), timeout_hits=u.sum(), diagnostic_hits=v.sum(), gamma=gamma,
          epsilon=.25, w=w, p_diagnostic=p, timeout_cost_per_solve=ref,
          diagnostic_cost_per_solve=divide(b.sum(), v.sum()), mix_hit_rate=rate,
          mix_work_per_attempt=work, mix_cost_per_solve=mix, mix_vs_timeout_ratio=ratio,
          bound_applicable=int(bool(ref)), bound_ratio=1.25 if ref else None,
          mc_seed=seed, mc_attempts=100000, mc_diagnostic_attempts=pick.sum(), mc_hits=solved,
          mc_cost_per_solve=mc, mc_ratio=divide(mc, ref), mc_se=se, mc_ratio_se=divide(se, ref))


def gpu(directory, lock, targets):
    names = ("gpu", "gpu_summary", "gpu_contrasts")
    present = [(directory/(name+".csv")).exists() for name in names]
    if not any(present):
        return 0
    require(all(present), "Incomplete GPU artifact set")
    raw = table(directory, "gpu", "cell", "method", "index")
    summary = table(directory, "gpu_summary", "cell", "split", "forest_seed", "method")
    compared = table(directory, "gpu_contrasts", "cell", "split", "forest_seed", "method", "reference")
    for ci, cell in enumerate(CELLS):
        key = (cell, "timing", "0")
        common = dict(wave=lock["wave"], target=targets[cell])
        positions = [set() for _ in range(21)]
        prefix = [set() for _ in range(21)]
        blocks = {}
        for method in METHODS:
            cutoff = policy_choice(lock, cell, 0, method)["cutoff"]
            times, hits, slots = [], [], []
            warnings = early = issues = 0
            abandoned = 0.
            for i in range(21):
                row = raw.pop((cell, method, str(i)))
                seed = 400500000 + 1000000*lock["wave"] + 10000*ci+i
                sec = float(row["seconds"])
                require(row["device"] == "mps" and math.isfinite(sec) and sec > 0, "Invalid GPU time")
                hit = int(row["hit"]) if row["hit"] else None
                warn = int(row["warning"])
                solved = hit is not None
                first = solved and hit <= 10
                require(not solved or (0 <= hit <= cutoff and hit % 5 == 0), "Invalid GPU hit")
                require(warn in (0,1) and not (warn and (solved or method == "Fixed")), "Bad warning")
                check(row, **common, seed=seed, cutoff=cutoff, solved=int(solved), early=int(first),
                      stop=hit if solved else 10 if warn else cutoff,
                      accepted=int(not first and not warn), measured=int(not first and method in PAID))
                times.append(sec)
                hits.append(solved)
                slots.append(int(row["position"]))
                positions[i].add(slots[-1])
                match = int(row["prefix_match"])
                prefix[i].add(match)
                early += first
                warnings += warn
                issues += 1-match
                abandoned += warn*sec
            for j in range(0, 21, 7):
                require(sorted(slots[j:j+7]) == list(range(7)), "Unbalanced method positions")
            total = math.fsum(times)
            check(summary.pop((*key, method)), **common, n=21, solves=sum(hits),
                  success_rate=sum(hits)/21, early=early, accepted=21-warnings-early,
                  warnings=warnings, measured=21-early if method in PAID else 0,
                  prefix_mismatches=issues, seconds=total, abandoned_seconds=abandoned,
                  mean_seconds=total/21, median_seconds=median(times),
                  seconds_per_solve=divide(total, sum(hits)))
            blocks[method] = [(sum(times[j:j+7]), sum(hits[j:j+7])) for j in range(0,21,7)]
        require(all(s == set(range(7)) for s in positions), "Unpaired GPU positions")
        require(all(s in ({0}, {1}) for s in prefix), "Inconsistent paired prefix flags")

        def price(method, indices):
            return divide(sum(blocks[method][i][0] for i in indices),
                          sum(blocks[method][i][1] for i in indices))

        for ref in METHODS:
            if ref == "TimeRich":
                continue
            values = []
            for ix in combinations_with_replacement(range(3), 3):
                delta = change(price("TimeRich", ix), price(ref, ix))
                if delta is not None:
                    values.extend([delta] * {1:1, 2:3, 3:6}[len(set(ix))])
            low = high = None
            if len(values) == 27:
                low, high = np.percentile(values, [2.5,97.5])
            check(compared.pop((*key, "TimeRich", ref)), **common, low=low, high=high,
                  pct=change(price("TimeRich", range(3)), price(ref, range(3))),
                  n_boot=27, valid_boot=len(values))
    require(not (raw or summary or compared), "Extra GPU rows")
    return len(CELLS)*21*len(METHODS)


def verify(directory):
    """Raise on incomplete or inconsistent artifacts. Returns checked row counts."""
    directory = Path(directory)
    lock = json.loads((directory/"lock.json").read_text())
    with (directory/"evaluation.jsonl").open() as stream:
        raw = index(map(json.loads, stream), "cell", "split", "index")
    keys = ("cell", "split", "forest_seed", "method")
    actions = table(directory, "decisions", *keys, "index")
    summary = table(directory, "summary", *keys)
    compared = table(directory, "contrasts", *keys, "reference")
    safety = table(directory, "fallback", *keys, "reference")
    counts = dict(starts=len(raw), decisions=len(actions), summaries=len(summary),
                  contrasts=len(compared), primary_intervals=32, fallback=len(safety))
    early, targets = 0, {}
    for ci, cell in enumerate(CELLS):
        for split, n in (("test", 256), ("shift", 64)):
            rows = observations((cell,split), raw, ci, split, lock["wave"], n)
            targets.setdefault(cell, rows[0]["target"])
            require(all(r["target"] == targets[cell] for r in rows), "Different targets within a cell")
            early += sum(r["hit"] is not None and r["hit"] <= 10 for r in rows)
            key = (cell, split, "0")
            data = {m: audit_method((*key,m), rows, actions, summary, lock) for m in METHODS}
            contrasts((*key, "TimeRich"), data, compared, ci)
            fallback(data, safety.pop((*key, "TimeRich", "Fixed")), 96100 + 10*ci + int(split=="shift"))
    require(not (raw or actions or summary or compared or safety), "Extra CPU rows")
    counts.update(early_hits=early, gpu_attempts=gpu(directory, lock, targets))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing one scored wave")
    print(json.dumps(verify(parser.parse_args().directory), sort_keys=True))
