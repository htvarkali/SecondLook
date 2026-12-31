"""One environment-model cell of paired, fully charged training measurements.

Both endpoints charge every attempt. A strict hit must recover the first passing
checkpoint of the full grid. Intervals resample matched training seeds and
condition on the charged table share and panel. The level is 98.75% for each
contrast, without simultaneous coverage across all competitors.
"""

from math import fsum, isclose, isfinite
from numbers import Integral, Real

import numpy as np

ARMS = ("full", "late", "schedule", "uniform", "single", "margin", "fixed", "move", "late_move")
CLOCKS = ("train_ns", "setup_ns", "check_ns", "order_ns")
STARTS = 18
DRAWS = 20_000
SEED = 197021
QUANTILES = (0.00625, 0.99375)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate(records):
    _require(set(records) == set(ARMS), "Missing or unexpected strategy")
    _require(all(len(v) == STARTS for v in records.values()), "Incomplete starts")
    full = records["full"]
    seeds = [row["seed"] for row in full]
    _require(len(set(seeds)) == STARTS, "Repeated seed")
    for arm in ARMS:
        for ref, row in zip(full, records[arm], strict=True):
            _require(isinstance(row["seed"], Integral) and row["seed"] == ref["seed"],
                     "Unpaired seed or row order")
            _require(all(isinstance(row[k], Real) and isfinite(row[k]) and row[k] >= 0
                         for k in (*CLOCKS, "ns")), "Invalid charged clock")
            components = fsum(row[k] for k in CLOCKS)
            _require(row["ns"] > 0 and isclose(row["ns"], components, rel_tol=1e-14,
                                               abs_tol=1e-6), "Unreconciled clocks")
            _require(all(isinstance(row[k], Integral) and row[k] >= 0
                         for k in ("items", "mismatch", "invalid", "wrong")), "Invalid count")
            first, hit = row["first"], row["hit"]
            _require(all(x is None or (isinstance(x, Integral) and x >= 0)
                         for x in (first, hit)), "Invalid checkpoint")
            _require(first == ref["first"] == ref["hit"], "Inconsistent full first hit")
            _require(hit is None or row["invalid"] or (first is not None and hit >= first),
                     "Verified hit before full first pass")


def _arm(rows):
    # Invalid acceptances cannot earn a verified hit. They also fail the gate.
    verified = [row["hit"] is not None and not row["invalid"] for row in rows]
    strict = [ok and row["hit"] == row["first"] for ok, row in zip(verified, rows)]
    hits, exact = int(sum(verified)), int(sum(strict))
    lost = sum(not ok and row["first"] is not None for ok, row in zip(verified, rows))
    delays = sum(int(row["hit"] - row["first"]) for ok, row in zip(verified, rows) if ok)
    ns = fsum(row["ns"] for row in rows)
    totals = {k: sum(int(row[k]) for row in rows) for k in ("items", "mismatch", "invalid", "wrong")}
    parts = {k.removesuffix("_ns"): fsum(row[k] for row in rows) for k in CLOCKS}
    report = dict(starts=len(rows), verified=hits, strict=exact, delayed=hits-exact,
                  lost=lost, first_differences=lost+hits-exact, delay_updates=delays,
                  ns=ns, ns_components=parts,
                  ms_per_hit=ns/1e6/hits if hits else None,
                  strict_ms=ns/1e6/exact if exact else None,
                  items_per_hit=totals["items"]/hits if hits else None,
                  ms_components={k: v/1e6/hits if hits else None for k, v in parts.items()},
                  **totals)
    values = np.array([[row["ns"] for row in rows], verified, strict], dtype=np.float64)
    return report, values


def _contrast(x, y, sampled_x, sampled_y, endpoint):
    """Positive means the first strategy uses less time per verified hit."""
    def point(span):
        hx, hy = x[endpoint, span].sum(), y[endpoint, span].sum()
        if not hx or not hy:
            return None
        left = x[0, span].sum() / hx
        right = y[0, span].sum() / hy
        return float(100 * (1 - left/right))

    valid = (sampled_x[endpoint] > 0) & (sampled_y[endpoint] > 0)
    intervals = [None, None]
    if valid.any():
        left = sampled_x[0, valid] / sampled_x[endpoint, valid]
        right = sampled_y[0, valid] / sampled_y[endpoint, valid]
        intervals = np.quantile(100 * (1 - left/right), QUANTILES, method="linear").tolist()
    return dict(percent=point(slice(None)), ci9875=intervals,
                undefined=int((~valid).sum()),
                halves=[point(slice(0, STARTS//2)), point(slice(STARTS//2, None))])


def _passes(comparison):
    lower = comparison["ci9875"][0]
    return (comparison["percent"] is not None and comparison["percent"] >= 3
            and lower is not None and lower > 0)


def summarize(records):
    """Compute the two timing gates without pooling devices or architectures."""
    _validate(records)
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, STARTS, size=(DRAWS, STARTS))
    arms, values, samples = {}, {}, {}
    for name in ARMS:
        arms[name], values[name] = _arm(records[name])
        # All strategies and both endpoints use the same matched draws.
        samples[name] = np.stack([v[indices].sum(axis=1) for v in values[name]])

    def compare(x, y):
        args = values[x], values[y], samples[x], samples[y]
        return dict(**_contrast(*args, 1), strict=_contrast(*args, 2))

    primary = {k: compare("move", k) for k in ARMS if k != "move"}
    later = {k: compare("late_move", k) for k in ("late", "schedule")}
    eligible = (arms["full"]["verified"] >= 14
                and all(not r["mismatch"] and not r["invalid"] for r in arms.values())
                and all(arms[k]["first_differences"] == 0 for k in ("move", "fixed")))
    method = eligible and all(_passes(primary[k]) for k in ("full", "uniform"))
    return dict(arms=arms, primary_vs=primary, later_vs=later, eligible=eligible, method=method,
                strongest=method and all(_passes(v) for v in primary.values()))
