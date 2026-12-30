"""Summaries and paired inference for frozen first-hit restart policies."""
import numpy as np
from sklearn.metrics import roc_auc_score

REFERENCES = ("Timeout", "Matched")
INTERVAL = (0.0025, 0.9975)  # Bonferroni for two contrasts in each of five settings.
PRICED = {"Curvature": "Matched", "TransferCurvature": "TransferMatched"}


def _cost(total, solves):
    """Gradient equivalents per solve. An empty denominator is undefined."""
    return float(total / solves) if solves else None


def _percent(value, reference):
    if value is None or reference is None or reference <= 0:
        return None
    return float(100 * (value / reference - 1))


def _break_even(reference, solves, base, measured):
    # A negative crossing means even a free diagnostic is too costly.
    if reference is None or not solves or not measured:
        return None
    return float((reference * solves - base) / measured)


def _bootstrap(policies, seed, B):
    """Use the same indices for all three methods and both ratio denominators."""
    rng = np.random.default_rng(seed)
    n = len(policies["Curvature"]["cost"])
    draws = {name: np.full(B, np.nan) for name in REFERENCES}
    # Batching bounds the size of the gathered arrays for large cohorts.
    for first in range(0, B, 256):
        last = min(first + 256, B)
        indices = rng.integers(n, size=(last - first, n))
        ratios = {}
        for name in ("Curvature", *REFERENCES):
            policy = policies[name]
            total = policy["cost"][indices].sum(axis=1, dtype=float)
            solves = policy["success"][indices].sum(axis=1)
            ratios[name] = np.divide(total, solves, out=np.full_like(total, np.nan),
                                     where=solves > 0)
        for name in REFERENCES:
            ref = ratios[name]
            valid = np.isfinite(ratios["Curvature"]) & (ref > 0)
            block = draws[name][first:last]
            block[valid] = 100 * (ratios["Curvature"][valid] / ref[valid] - 1)
    return draws


def _check_inputs(hits, policies):
    if hits.ndim != 1 or not len(hits) or np.any(hits < 0) or not np.all(np.isfinite(hits)):
        raise ValueError("Expected a nonempty vector of nonnegative first-hit times")
    for name, policy in policies.items():
        for key in ("cost", "success", "measured", "warning", "score", "surcharge"):
            if policy[key].shape != hits.shape:
                raise ValueError(f"{name}.{key} must have one value per start")
        for key in ("cost", "surcharge"):
            if not np.all(np.isfinite(policy[key])) or np.any(policy[key] < 0):
                raise ValueError(f"{name}.{key} must be finite and nonnegative")
        if np.any(policy["cost"] < policy["surcharge"]):
            raise ValueError(f"{name} cost must include its diagnostic surcharge")


def summarize(setting: str, split: int, deadline: int, hits: np.ndarray,
              policies: dict[str, dict[str, np.ndarray]], price: float,
              seed: int, B: int = 5000) -> tuple[list[dict], list[dict]]:
    """Return flat summary and contrast rows for csv.DictWriter.

    Missing quantities are None (empty CSV cells). Failures count unmodified
    deadline misses. Success rates reflect policy decisions. Sensitivity prices
    change only the amount charged, leaving decisions and outcomes fixed.
    """
    _check_inputs(hits, policies)
    if B < 1 or not np.isfinite(price) or price < 0:
        raise ValueError("Need positive bootstrap count and finite nonnegative price")
    failed = hits > deadline
    totals = {k: float(p["cost"].sum(dtype=float)) for k, p in policies.items()}
    solves = {k: int(p["success"].sum()) for k, p in policies.items()}
    costs = {k: _cost(totals[k], solves[k]) for k in policies}
    summary = []
    for name, policy in policies.items():
        survivors = hits > (1000 if name == "Late" else 100)
        labels = failed[survivors]
        auc = None
        if name != "Timeout" and labels.any() and not labels.all():
            auc = float(roc_auc_score(labels, policy["score"][survivors]))
        measured = int(policy["measured"].sum())
        row = dict(setting=setting, split=split, method=name, n=len(hits),
                   failures=int(failed.sum()), solves=solves[name],
                   success_rate=solves[name] / len(hits),
                   warnings=int(policy["warning"].sum()),
                   foregone=int((policy["warning"] & ~failed).sum()),
                   measured_rate=measured / len(hits), auc=auc, cost=costs[name],
                   vs_timeout_pct=_percent(costs[name], costs["Timeout"]),
                   free_cost=None, measured_cost=None,
                   break_even_timeout=None, break_even_matched=None)
        if name in PRICED:
            base = totals[name] - float(policy["surcharge"].sum(dtype=float))
            row.update(free_cost=_cost(base, solves[name]),
                       measured_cost=_cost(base + price * measured, solves[name]),
                       break_even_timeout=_break_even(costs["Timeout"], solves[name], base, measured),
                       break_even_matched=_break_even(costs.get(PRICED[name]), solves[name], base, measured))
        summary.append(row)

    # Only the primary split has planned intervals. If any replicate is undefined,
    # withhold that interval instead of conditioning on success.
    draws = _bootstrap(policies, seed, B) if split == 1 else {}
    contrasts = []
    for ref in REFERENCES:
        pct = _percent(costs["Curvature"], costs[ref])
        valid = int(np.isfinite(draws[ref]).sum()) if ref in draws else 0
        low = high = None
        if pct is not None and valid == B:
            low, high = map(float, np.quantile(draws[ref], INTERVAL))
        contrasts.append(dict(setting=setting, split=split, reference=ref, pct=pct,
                              low=low, high=high, valid_boot=valid, n_boot=B if draws else 0))
    return summary, contrasts
