"""Counterfactual replay for one cell at a time. No retraining during scoring."""
from dataclasses import dataclass, replace
from fractions import Fraction as F

import numpy as np
from sklearn.base import clone

from diagnostics import policies
from diagnostics.policies.policy import CUTS, D, H, T, Policy
from extensions.decisions import _targets


@dataclass(frozen=True)
class Bundle:
    primary: Policy
    control: Policy


def _control(rows):
    """Swap the four acquired features only. Ignore absent signals on early hits."""
    result = []
    for row in rows:
        live = row["hit"] is None or row["hit"] > T
        signal = row.get("control", []) if live else []
        if live and (np.shape(signal) != (4,) or not np.isfinite(signal).all()):
            raise ValueError("four finite first-order signals required for every survivor")
        result.append(dict(row, extra=list(signal)))
    return result


def fit(fit_rows, tune_rows, *, seed=0, trees=128):
    """One cheap policy, two acquisition models trained with identical parameters."""
    primary = policies.fit(fit_rows, tune_rows, seed=seed, trees=trees)
    if primary.price is None:
        return Bundle(primary, primary)
    live = [r for r in _control(fit_rows) if r["hit"] is None or r["hit"] > T]
    hits = np.array([D+1 if r["hit"] is None else r["hit"] for r in live])
    features = np.array([[*r["cheap"], *r["extra"]] for r in live], dtype=float)
    models = dict(primary.base.models)
    models["TimeRich"] = clone(models["TimeRich"]).fit(features, _targets(hits, CUTS, T))
    control = replace(primary, base=replace(primary.base, models=models))
    return Bundle(primary, control)


def _ratio(a, b):
    return None if not b else F(a)/b


def _number(value):
    return None if value is None else float(value)


def _routing(cheap, full, selected):
    """Centered gains for one signal. Inputs are in the same seed order."""
    n = len(cheap)
    live = sum(a["gate"] for a in full)
    routed = sum(a["gate"] for a in selected)
    p = _ratio(routed, live)
    # With no survivors, route neither method. The conditional rate is undefined.
    rate = p or F(0)
    fields = ("cost", "success", "bought", "gate")
    means = {k: F(0) for k in fields}
    work = hits = fees = 0
    for b, a, g in zip(cheap, full, selected, strict=True):
        alive = b["hit"] is None or b["hit"] > T
        chosen = a if g["gate"] else b
        if (a["gate"] != alive or (g["gate"] and not alive)
                or any(g[k] != chosen[k] for k in ("cost", "success", "bought", "stop"))):
            raise ArithmeticError("gate and actions disagree")
        for k in fields:
            means[k] += b[k] + rate*(a[k]-b[k])
        center = g["gate"]-rate
        work += center*(a["stop"]-b["stop"])
        hits += center*(a["success"]-b["success"])
        fees += center*(a["bought"]-b["bought"])*H
    selected_hits = sum(a["success"] for a in selected)
    selected_cost = _ratio(sum(a["cost"] for a in selected), selected_hits)
    random_cost = _ratio(means["cost"], means["success"])
    if fees or means["gate"] != routed or means["bought"] != sum(a["bought"] for a in selected):
        raise ArithmeticError("expected budget mismatch")
    cov = difference = work_term = solve_term = None
    if random_cost is not None:
        cov = _ratio(work-random_cost*hits, live)
        if selected_hits:
            work_term = F(work)/selected_hits
            solve_term = -random_cost*hits/selected_hits
            difference = selected_cost-random_cost
            if difference != work_term + solve_term:
                raise ArithmeticError("routing decomposition failed")
    terms = dict(n=n, live=live, routed=routed, p=_number(p),
                 centered_work=float(work), centered_hits=float(hits), centered_fees=float(fees),
                 live_covariance=_number(cov), work_term=_number(work_term),
                 solve_term=_number(solve_term), selected_minus_random=_number(difference))
    return means, terms


def _crossing(total, reference):
    if reference is None or not total["success"] or not total["bought"]:
        return None
    return float(H + (reference*total["success"]-total["cost"])/total["bought"])


def _pct(value, reference):
    return None if value is None or not reference else float(100*(value/reference-1))


def evaluate(bundle, rows, *, transfer=False):
    """Return flat summary and routing decomposition tables for disjoint starts."""
    if not rows:
        raise ValueError("empty cohort")
    p, q = bundle.primary, bundle.control
    if transfer:
        # The caller explicitly requests a different scoring setting. No retuning.
        target = dict(cell=rows[0]["cell"], target=rows[0]["target"])
        p, q = replace(p, **target), replace(q, **target)
    meta = dict(source=bundle.primary.cell, cell=p.cell, target=p.target, cutoff=p.cutoff)
    _, primary = policies.evaluate(p, rows)
    _, control = policies.evaluate(q, _control(rows))
    actions = {method: [r for r in primary if r["method"] == method] for method in policies.METHODS}
    for method in ("Paid", "Selective"):
        actions[method+"Control"] = [r for r in control if r["method"] == method]
    if [r["gate"] for r in actions["Selective"]] != [r["gate"] for r in actions["SelectiveControl"]]:
        raise ArithmeticError("gate differs between acquired signals")
    seeds = [r["seed"] for r in rows]
    totals = {}
    for name, group in actions.items():
        if [r["seed"] for r in group] != seeds:
            raise ArithmeticError("misaligned starts")
        totals[name] = {k: sum(r[k] for r in group) for k in ("cost", "success", "bought", "gate")}
    terms = []
    for full, selected, random in (("Paid", "Selective", "Random"),
                                   ("PaidControl", "SelectiveControl", "RandomControl"),
                                   ("WaitAll", "Wait", "RandomWait")):
        totals[random], parts = _routing(actions["Cheap"], actions[full], actions[selected])
        terms.append(dict(**meta, method=selected, reference=random, **parts))
    costs = {name: _ratio(t["cost"], t["success"]) for name, t in totals.items()}
    hits = sum(r["hit"] is not None for r in rows)
    summary = []
    for name, t in totals.items():
        cost = costs[name]
        summary.append(dict(**meta, method=name, n=len(rows), routed=float(t["gate"]),
                            bought=float(t["bought"]), solves=float(t["success"]),
                            foregone=float(hits-t["success"]), spend=float(t["cost"]),
                            work=float(t["cost"]-H*t["bought"]), cost=_number(cost),
                            vs_cheap_pct=_pct(cost, costs["Cheap"]),
                            vs_wait_pct=_pct(cost, costs["Wait"]),
                            fee_tie_cheap=_crossing(t, costs["Cheap"]),
                            fee_tie_wait=_crossing(t, costs["Wait"])))
    return summary, terms
