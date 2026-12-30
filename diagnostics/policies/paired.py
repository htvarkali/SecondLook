"""Check offline decisions against raw prefixes, then aggregate matched starts."""
import numpy as np

from .policy import D, H, METHODS, T, U, comparison, evaluate


def _require(ok, detail):
    if not ok:
        raise ValueError(f"decision audit failed for {detail}")


def _predictions(p, rows):
    """Use raw tree outputs and original TimeCheap, independently of policy routing."""
    n = len(rows)
    times = np.full(n, np.inf)
    x, rich, later = np.zeros((n, 24)), np.zeros((n, 28)), np.zeros((n, 25))
    for i, r in enumerate(rows):
        history = r["accuracy"]
        _require(all(0 <= a <= 1 for a in history), "monitor range")
        cross = np.flatnonzero(np.asarray(history) >= p.target)
        if cross.size:
            times[i] = 5*cross[0]
        _require(r["hit"] == (None if not cross.size else times[i])
                 and r["stop"] == min(times[i], D), "first hit")
        if times[i] > T:
            x[i] = r["cheap"]
            rich[i] = [*r["cheap"], *r["extra"]]
            _require(list(r["cheap"][1:12:5]) == list(history[:3]), "monitor prefix")
        if times[i] > U:
            later[i] = [*r["cheap"], history[3]]
    cheap = p.base.evaluate((times, x, rich))["TimeCheap"]
    live, late = times > T, times > U
    gate = np.zeros(n, bool)
    paid = np.full(n, p.cutoff)
    wait = np.where(late, p.cutoff, U)
    if p.price is not None and live.any():
        k = (p.cutoff-T)//5
        cdf = p.base.models["TimeCheap"].predict(x[live])[:, :k]
        masses = cdf - np.column_stack((np.zeros(len(cdf)), cdf[:, :-1]))
        rewards = p.price - 5*np.arange(1, k+1)
        expected = masses @ rewards - (1-cdf[:, -1])*(p.cutoff-T)
        gain = masses @ np.maximum(rewards, 0.) - np.maximum(expected, 0.)
        _require(p.gate_floor >= H, "gate floor")
        gate[live] = gain > p.gate_floor
        y = p.base.models["TimeRich"].predict(rich[live])
        keep = p.price*y[:, k-1] > (p.cutoff-T)*y[:, y.shape[1]//2+k-1]
        paid[live] = np.where(keep, p.cutoff, T)
        if p.delay is not None and late.any():
            z = p.delay.predict(later[late])
            keep = p.price*z[:, k-2] > (p.cutoff-U)*z[:, z.shape[1]//2+k-2]
            wait[late] = np.where(keep, p.cutoff, U)
    return cheap, gate, paid, wait


def _audit(p, split, rows, paired):
    cheap, gate, paid, wait = _predictions(p, rows)
    index = {(r["method"], r["seed"]): r for r in paired}
    _require(len(paired) == len(index) == len(METHODS)*len(rows), "action count")
    for i, row in enumerate(rows):
        hit = row["hit"]
        time = np.inf if hit is None else hit
        base = int(cheap["planned"][i])
        for method in METHODS:
            a = index.get((method, row["seed"]))
            _require(a is not None and a["cell"] == p.cell and a["hit"] == hit, "row match")
            routed = time > T and method != "Cheap" and (method in ("Paid", "WaitAll") or gate[i])
            bought = routed and method in ("Paid", "Selective")
            if not routed:
                limit = base
            elif bought:
                limit = paid[i]
            elif method == "OracleMimic":
                limit = p.cutoff if time > U and paid[i] > T else U
            else:
                limit = wait[i]
            solve, stop = time <= limit, min(time, limit)
            _require((a["gate"], a["bought"], a["limit"], a["stop"], a["success"], a["cost"])
                     == (routed, bought, limit, stop, solve, stop+H*bought),
                     (p.cell, split, row["seed"], method))
            if method == "Cheap":
                for key in ("cost", "success", "stop"):
                    _require(a[key] == cheap[key][i], "TimeCheap agreement")
            a.update(split=split, fee=H*int(bought), foregone=bool(hit is not None and not solve),
                     gained_vs_cheap=bool(solve and not cheap["success"][i]),
                     lost_vs_cheap=bool(not solve and cheap["success"][i]))


def _pct(value, reference):
    return None if value is None or not reference else 100*(value/reference-1)


def _summary(p, split, rows, paired, original):
    counts = comparison(paired, p.cutoff)
    if counts["net"] is not None:
        _require(counts["net"] <= counts["net_upper"] + 1e-8, "disagreement bound")
    costs = {r["method"]: r["cost"] for r in original}
    _require(len(original) == len(METHODS) and set(costs) == set(METHODS)
             and all(r["cell"] == p.cell for r in original), "summary coverage")
    n = len(rows)
    early = sum(r["hit"] is not None and r["hit"] <= T for r in rows)
    for row in original:
        method = row["method"]
        group = [a for a in paired if a["method"] == method]
        count = {k: sum(a[k] for a in group) for k in
                 ("cost", "success", "gate", "bought", "foregone", "gained_vs_cheap", "lost_vs_cheap")}
        ratio = count["cost"]/count["success"] if count["success"] else None
        _require((row["n"], row["spend"], row["solves"], row["cost"]) ==
                 (n, count["cost"], count["success"], ratio), "summary totals")
        _require(all(row[k] == count[k] for k in ("gate", "bought", "foregone")), "summary counts")
        yield dict(**row, split=split, early=early, live=n-early, success_rate=row["solves"]/n,
                   gate_rate=row["gate"]/(n-early) if n > early else None,
                   buy_rate=row["bought"]/(n-early) if n > early else None,
                   fee=H*row["bought"], gained_vs_cheap=count["gained_vs_cheap"],
                   lost_vs_cheap=count["lost_vs_cheap"], vs_cheap_pct=_pct(ratio, costs["Cheap"]),
                   vs_selective_pct=_pct(ratio, costs["Selective"]),
                   **{f"wait_{k}": v if method == "Wait" else None for k, v in counts.items()})


def tables(policies, data):
    """Return all actions and summaries, separately for ordinary and shifted starts."""
    expected = {(cell, split) for cell in policies for split in ("test", "shift")}
    _require(policies and set(data) == expected, "complete test and shift cohorts")
    actions, summary = [], []
    used = set().union(*(p.used for p in policies.values()))
    for cell, p in sorted(policies.items()):
        _require(p.cell == cell, "policy key")
        for split in ("test", "shift"):
            rows = data[cell, split]
            for r in rows:
                _require(r.get("split", split) == split and r["seed"] not in used, "split or seed")
                used.add(r["seed"])
            original, paired = evaluate(p, rows)
            _audit(p, split, rows, paired)
            actions.extend(paired)
            summary.extend(_summary(p, split, rows, paired, original))
    return actions, summary
