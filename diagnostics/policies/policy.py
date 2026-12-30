"""Compare acquiring extra signals with spending updates on training instead."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from extensions import decisions

T, U, D, H = 10, 15, 80, 4
CUTS = np.arange(U, D+1, 5)
METHODS = ("Cheap", "Paid", "Selective", "Wait", "WaitAll", "OracleMimic")


def _check(rows, cell, target, used):
    if not rows:
        raise ValueError("empty cohort")
    for r in rows:
        key = r["seed"]
        if key in used or (r["cell"], r["target"]) != (cell, target):
            raise ValueError("overlapping starts or mismatched setting")
        used.add(key)
        t = D if r["hit"] is None else r["hit"]
        if (r["method"] != "Record" or r["stop"] != t or t not in range(0, D+1, 5)
                or len(r["accuracy"]) != 1+t//5 or r.get("warning", False)
                or next((5*j for j, a in enumerate(r["accuracy"]) if a >= target), None) != r["hit"]):
            raise ValueError("expected complete monitoring through first hit or deadline")
        if t > T and (len(r["cheap"]) != 24 or len(r["extra"]) != 4):
            raise ValueError("incomplete survivor features")


def _arrays(rows):
    hit = np.array([D+1 if r["hit"] is None else r["hit"] for r in rows])
    cheap = np.zeros((len(rows), 24))
    extra = np.zeros((len(rows), 4))
    later = np.zeros(len(rows))
    for i in np.flatnonzero(hit > T):
        cheap[i], extra[i] = rows[i]["cheap"], rows[i]["extra"]
        if hit[i] > U:
            later[i] = rows[i]["accuracy"][U//5]
    return hit, cheap, np.column_stack((cheap, extra)), np.column_stack((cheap, later))


def information(cdf, cuts, price):
    """Conditional value of knowing the hit time versus the best binary action."""
    pmf = np.diff(cdf, axis=1, prepend=0.)
    upside = pmf @ np.maximum(price - (cuts-T), 0)
    expected = pmf @ (price - (cuts-T)) - (1-cdf[:, -1])*(cuts[-1]-T)
    return np.maximum(0., upside - np.maximum(0., expected))


@dataclass(frozen=True)
class Policy:
    cell: str
    target: float
    used: frozenset
    base: decisions.Policy
    delay: object
    price: float | None
    gate_floor: float | None

    @property
    def cutoff(self):
        return self.base.choices["TimeCheap"].cutoff

    def spec(self):
        return dict(cell=self.cell, target=self.target, cutoff=self.cutoff, price=self.price,
                    gate_floor=self.gate_floor, delayed_forest=self.delay is not None,
                    checkpoint=T, wait_until=U, fee=H, trees=self.base.trees,
                    seed=self.base.seed, fit_value=self.base.fit_value,
                    multiplier=self.base.choices["TimeCheap"].multiplier)

    def value(self, cheap):
        if not len(cheap) or self.price is None:
            return np.zeros(len(cheap))
        p, _ = decisions._time_outputs(self.base.models["TimeCheap"], cheap, CUTS, T)
        j = self.base.cutoffs.index(self.cutoff)+1
        return information(p[:, :j], CUTS[:j], self.price)

    def screen(self, cheap):
        """Only the uncharged prefix is available here. Return (continue, buy)."""
        keep = self.base._predict("TimeCheap", cheap) > T
        buy = (np.zeros(len(cheap), bool) if self.gate_floor is None
               else self.value(cheap) > self.gate_floor)
        return keep, buy

    def paid(self, rich):
        if not len(rich) or self.price is None:
            return np.ones(len(rich), bool)
        p, w = decisions._time_outputs(self.base.models["TimeRich"], rich, CUTS, T)
        j = self.base.cutoffs.index(self.cutoff)
        return self.price*p[:, j] > w[:, j]

    def waited(self, later):
        if not len(later) or self.delay is None:
            return np.full(len(later), self.cutoff > U)
        p, w = decisions._time_outputs(self.delay, later, CUTS[1:], U)
        j = self.base.cutoffs.index(self.cutoff)-1
        return self.price*p[:, j] > w[:, j]


def fit(fit_rows, tune_rows, *, seed=0, trees=128):
    """Fit on one setting's ordered Record rows. Keep tune and score seeds separate."""
    if not fit_rows:
        raise ValueError("empty fit cohort")
    cell, target = fit_rows[0]["cell"], fit_rows[0]["target"]
    used = set()
    for rows in (fit_rows, tune_rows):
        _check(rows, cell, target, used)
    hit, x, rich, later = _arrays(fit_rows)
    tune = _arrays(tune_rows)
    base = decisions.fit((hit, x, rich), tune[:3], t=T, deadline=D, cutoffs=CUTS,
                         h=H, seed=seed, trees=trees)
    rule = base.choices["TimeCheap"]
    price = None if rule.fallback else rule.multiplier * base.fit_value
    delay = None
    late = hit > U
    if price is not None and rule.cutoff > U and late.any():
        delay = RandomForestRegressor(n_estimators=trees, min_samples_leaf=5,
                                      max_features="sqrt", random_state=seed, n_jobs=1)
        delay.fit(later[late], decisions._targets(hit[late], CUTS[1:], U))
    args = (cell, target, frozenset(used), base, delay, price)
    if price is None:
        return Policy(*args, None)
    scores = Policy(*args, None).value(tune[1][tune[0] > T])
    return Policy(*args, max(float(H), float(np.median(scores))))


def _routes(hit, cheap, paid, waited, gate, cutoff):
    """The imitation control is deliberately infeasible without teacher access."""
    live, late = hit > T, hit > U
    no = np.zeros(len(hit), bool)
    basic = np.where(cheap, cutoff, T)
    buy = np.where(paid, cutoff, T)
    wait = np.where(late & waited, cutoff, U)
    mimic = np.where(late & paid, cutoff, U)
    return {
        "Cheap": (basic, no, no),
        "Paid": (buy, live, live),
        "Selective": (np.where(gate, buy, basic), gate, gate),
        "Wait": (np.where(gate, wait, basic), gate, no),
        "WaitAll": (wait, live, no),
        "OracleMimic": (np.where(gate, mimic, basic), gate, no),
    }


def evaluate(policy, rows):
    """Return summary and paired rows. Never retrain or score an in-sample seed."""
    _check(rows, policy.cell, policy.target, set(policy.used))
    hit, x, rich, later = _arrays(rows)
    live, late = hit > T, hit > U
    cheap, paid, waited, gate = np.zeros((4, len(hit)), bool)
    cheap[live], gate[live] = policy.screen(x[live])
    # Evaluate full-coverage controls too, sharing predictions only within a method family.
    paid[live] = policy.paid(rich[live])
    waited[late] = policy.waited(later[late])
    summary, paired = [], []
    for name, (limit, active, bought) in _routes(hit, cheap, paid, waited, gate, policy.cutoff).items():
        limit = np.where(live, limit, hit)
        stop, success = np.minimum(limit, hit), hit <= limit
        cost = stop + H*bought
        spend, solves = int(cost.sum()), int(success.sum())
        summary.append(dict(cell=policy.cell, method=name, n=len(rows), solves=solves, spend=spend,
                            cost=spend/solves if solves else None, bought=int(bought.sum()),
                            gate=int(active.sum()), foregone=int(((hit <= D) & ~success).sum())))
        paired.extend(dict(cell=policy.cell, seed=r["seed"], method=name, hit=r["hit"],
                           limit=int(limit[i]), stop=int(stop[i]), success=bool(success[i]),
                           cost=int(cost[i]), bought=bool(bought[i]), gate=bool(active[i]))
                      for i, r in enumerate(rows))
    return summary, paired


def comparison(paired, cutoff):
    """Paired wait-minus-selective accounting, including a sharp disagreement bound."""
    paid = {r["seed"]: r for r in paired if r["method"] == "Selective"}
    wait = {r["seed"]: r for r in paired if r["method"] == "Wait"}
    if not paid or paid.keys() != wait.keys():
        raise ValueError("unpaired policies")
    total = sum(r["cost"] for r in paid.values())
    solves = sum(r["success"] for r in paid.values())
    g = abandoned = during = extra = lost = fp = fn = delay = residual = 0
    for seed, a in paid.items():
        b = wait[seed]
        if a["gate"] != b["gate"] or a["hit"] != b["hit"]:
            raise ValueError("unaligned gate or hit")
        if not a["gate"]:
            continue
        g += 1
        hit = D+1 if a["hit"] is None else a["hit"]
        keep = a["limit"] > T
        abandoned += int(not keep)
        delay += 0 if keep else min(hit-T, U-T)
        if hit <= U:
            during += int(not keep)
        elif cutoff > U:
            diff = int(b["limit"] > U)-int(keep)
            residual += diff*(min(hit, cutoff)-U)
            fp += int(diff > 0)
            fn += int(diff < 0)
            extra += int(diff > 0 and hit <= cutoff)
            lost += int(diff < 0 and hit <= cutoff)
    change = sum(r["cost"] for r in wait.values())-total
    gains = during+extra-lost
    if change != delay-H*g+residual or sum(r["success"] for r in wait.values()) != solves+gains:
        raise ArithmeticError("paired decomposition failed")
    price = total/solves if solves else None
    bound = None if not solves else (delay-H*g-price*during + (cutoff-U)*fp + max(price-5, 0)*fn)
    return dict(gated=g, abandoned=abandoned, delay=delay, fees=H*g, residual=residual,
                during=during, extra=extra, lost=lost, wait_only=fp, paid_only=fn,
                delta_work=change, delta_hits=gains, net=change-price*gains if solves else None,
                net_upper=bound)
