"""Within-cell replay of frozen image policies. No fitting, file or device work."""
from collections import defaultdict
from itertools import product
from math import expm1, isfinite, sqrt
from statistics import NormalDist

import numpy as np

import decisions
import timing
from fallback import summarize_fallback
from training import CELLS

REFERENCES = ("Fixed", "TimeCheap", "TimeControl", "MissRich")
METHODS = decisions.METHODS + ("TimeControl",)
ALPHA = .05 / (len(CELLS) * len(REFERENCES))
DRAWS = 20_000


def _clean(row):
    """Flat CSV fields with undefined quantities represented by None."""
    out = {}
    for k, x in row.items():
        if isinstance(x, np.generic):
            x = x.item()
        out[k] = None if isinstance(x, float) and not isfinite(x) else x
    return out


def solve_probability(cost, success, budget=160):
    """Renewal recursion under the empirical law of independent attempts."""
    work, win = np.asarray(cost), np.asarray(success, bool)
    if (work.ndim != 1 or not len(work) or work.shape != win.shape or budget < 0
            or not np.isfinite(work).all() or (work < 0).any() or (work != np.rint(work)).any()
            or (work[~win] == 0).any()):
        raise ValueError("Need integer work and strictly positive costs for all failures")
    c = np.minimum(work, budget + 1).astype(int)
    # The first attempt either solves directly, or spends d and starts over.
    direct = np.cumsum(np.bincount(c[win], minlength=budget+1)) / len(c)
    failures = np.bincount(c[~win], minlength=budget+1) / len(c)
    p = np.zeros(budget+1)
    for b in range(budget+1):
        p[b] = direct[b] + failures[1:b+1] @ p[:b][::-1]
    return float(np.clip(p[-1], 0, 1))


def _precision(a, b):
    """Paired log-ratio influence SD and approximate 80% power savings scale."""
    if len(a["cost"]) < 2:
        return None, None
    terms = []
    for obj in (a, b):
        spend, solved = obj["cost"], obj["success"]
        if not spent_positive(spend, solved):
            return None, None
        terms.append(spend / spend.mean() - solved / solved.mean())
    sd = float(np.std(terms[0] - terms[1], ddof=1))
    normal = NormalDist()
    z = normal.inv_cdf(1 - ALPHA/2) + normal.inv_cdf(.8)
    return sd, -100 * expm1(-z*sd/sqrt(len(terms[0])))


def spent_positive(spend, solved):
    return bool(spend.sum() > 0 and solved.any())


def _compare(results, common, costs, cell_index):
    rows = []
    primary = common["split"] == "test"
    for ref in REFERENCES:
        if primary:
            row = decisions.paired(results, "TimeRich", ref, seed=91200+cell_index,
                                   B=DRAWS, alpha=ALPHA)
            sd, mde = _precision(results["TimeRich"], results[ref])
        else:
            pct = 100 * (costs["TimeRich"]/costs[ref] - 1) if (
                costs["TimeRich"] is not None and costs[ref]) else None
            row = dict(method="TimeRich", reference=ref, pct=pct, low=None, high=None,
                       n_boot=0, valid_boot=0)
            sd, mde = None, None
        rows.append(dict(common, **row, influence_sd=sd, mde_pct=mde))
    incremental = all(r["high"] is not None and r["high"] < 0 for r in rows)
    cheap = next(r["pct"] for r in rows if r["reference"] == "TimeCheap")
    for row in rows:
        row["incremental_cell"] = int(incremental) if primary else None
        row["qualifying_cell"] = int(incremental and cheap is not None and cheap <= -15) if primary else None
    return rows


def _inputs(cell, records, policy):
    if not records or len({r["seed"] for r in records}) != len(records):
        raise ValueError("Expected unique nonempty records for one cell")
    hit = np.array([np.inf if r["hit"] is None else r["hit"] for r in records])
    secondary = np.array([r["secondary"] for r in records], dtype=float)
    cheap = np.full((len(records), 24), np.nan)
    extra, control = (np.full((len(records), 4), np.nan) for _ in range(2))
    for i, r in enumerate(records):
        if r["cell"] != cell or r["method"] != "Record" or r["device"] != "cpu":
            raise ValueError("Expected CPU Record attempts from the requested cell")
        if hit[i] > policy.t:
            for key, x in (("cheap", cheap), ("extra", extra), ("control", control)):
                if len(r[key]) != x.shape[1]:
                    raise ValueError(f"Missing or malformed survivor features: {key}")
                x[i] = r[key]
    if (not np.array_equal(np.isfinite(secondary), np.isfinite(hit))
            or np.any((secondary < 0) | (secondary > 1))):
        raise ValueError("Need a withheld accuracy for each first hit only")
    return hit, secondary, cheap, np.column_stack((cheap, extra)), np.column_stack((cheap, control))


def analyze(cell, split, records, policy, control_policy, forest_seed=0):
    """Return flat tables. Sensitivity fits contribute only descriptive summaries."""
    if split not in ("test", "shift") or forest_seed not in (0, 1, 2):
        raise ValueError("Unknown split or forest seed")
    if any(getattr(policy, k) != getattr(control_policy, k) for k in ("t", "deadline", "h", "cutoffs")):
        raise ValueError("The control must share the policy's grid and price")
    i = CELLS.index(cell)
    hit, secondary, cheap, rich, control = _inputs(cell, records, policy)
    results = policy.evaluate((hit, cheap, rich))
    results["TimeControl"] = control_policy.evaluate((hit, cheap, control))["TimeRich"]
    common = dict(cell=cell, split=split, forest_seed=int(forest_seed))
    summaries, actions = [], []
    for stats in decisions.summarize(results):
        method = stats["method"]
        r = results[method]
        choice = (control_policy.choices["TimeRich"] if method == "TimeControl"
                  else policy.choices[method])
        solved = r["success"]
        foregone = r["warning"] & np.isfinite(hit)
        metrics = dict(common, **stats, cutoff=choice.cutoff, foregone=int(foregone.sum()),
                       secondary=float(secondary[solved].mean()) if solved.any() else None,
                       zero_hit_upper95=None if solved.any() else 1-.05**(1/len(records)),
                       p_solve_160=solve_probability(r["cost"], solved))
        summaries.append(metrics)
        if not forest_seed:
            for j, record in enumerate(records):
                actions.append(_clean(dict(common, method=method, index=j, seed=record["seed"],
                                           hit=record["hit"], planned=r["planned"][j],
                                           stop=r["stop"][j], success=int(solved[j]),
                                           warning=int(r["warning"][j]), foregone=int(foregone[j]),
                                           surcharge=r["surcharge"][j], cost=r["cost"][j],
                                           secondary=secondary[j] if solved[j] else None)))
    if forest_seed:
        return {"summary": summaries}
    costs = {s["method"]: s["cost"] for s in summaries}
    comparisons = _compare(results, common, costs, i)
    a, b = results["Fixed"], results["TimeRich"]
    fallback = summarize_fallback(a["cost"], a["success"], b["cost"], b["success"], policy.t,
                                  policy.choices["Fixed"].cutoff, policy.choices["TimeRich"].cutoff,
                                  policy.h, 96100 + 10*i + int(split == "shift"))
    return dict(summary=summaries, decisions=actions, contrasts=comparisons,
                fallback=[_clean(dict(common, method="TimeRich", reference="Fixed", **fallback))])


def _gpu_blocks(rows):
    """Validate three complete, paired Latin-square blocks before resampling."""
    k = len(METHODS)
    grouped = defaultdict(dict)
    for r in rows:
        i, method = int(r["index"]), r["method"]
        if method not in METHODS or method in grouped[i] or r["device"] != "mps":
            raise ValueError("Unexpected or duplicate GPU row")
        grouped[i][method] = r
    if set(grouped) != set(range(3*k)):
        raise ValueError("Expected exactly three complete timing blocks")
    paired_seeds = set()
    for group in grouped.values():
        seeds = {int(r["seed"]) for r in group.values()}
        if (len(seeds) != 1 or seeds & paired_seeds or set(group) != set(METHODS)
                or {int(r["position"]) for r in group.values()} != set(range(k))):
            raise ValueError("Unpaired GPU seeds or missing positions")
        paired_seeds.update(seeds)
    totals = {}
    for method in METHODS:
        group = [grouped[i][method] for i in range(3*k)]
        positions = np.array([int(r["position"]) for r in group]).reshape(3, k)
        if not np.all(np.sort(positions, axis=1) == np.arange(k)):
            raise ValueError("Unbalanced GPU order block")
        totals[method] = np.array([(float(r["seconds"]), int(r["solved"])) for r in group]
                                  ).reshape(3, k, 2).sum(axis=1)
    return totals


def _timing_delta(a, b):
    if not a[1] or not b[1] or b[0] <= 0:
        return None
    return float(100 * ((a[0] / a[1]) / (b[0] / b[1]) - 1))


def gpu_analysis(rows):
    """Enumerate all 3^3 ordered paired block draws for descriptive 95% limits."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["cell"], int(r["wave"]), float(r["target"])].append(r)
    summaries, comparisons = [], []
    draws = np.array(list(product(range(3), repeat=3)))
    for (cell, wave, target), group in sorted(groups.items()):
        totals = _gpu_blocks(group)
        common = dict(cell=cell, wave=wave, target=target, forest_seed=0, split="timing")
        summaries.extend(dict(common, **s) for s in timing.summarize(group))
        a = totals["TimeRich"]
        for ref, b in totals.items():
            if ref == "TimeRich":
                continue
            values = [_timing_delta(x, y) for x,y in zip(a[draws].sum(1), b[draws].sum(1))]
            valid = sum(v is not None for v in values)
            low, high = (None, None)
            if valid == len(values):
                low, high = map(float, np.quantile(values, [.025, .975]))
            comparisons.append(dict(common, method="TimeRich", reference=ref,
                                    pct=_timing_delta(a.sum(0), b.sum(0)), low=low, high=high,
                                    valid_boot=valid, n_boot=len(values)))
    return dict(gpu_summary=summaries, gpu_contrasts=comparisons)
