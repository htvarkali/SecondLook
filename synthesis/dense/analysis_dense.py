"""Paired dense benchmark costs for verified and original first hits.

Each cost includes failed attempts. Every arm and endpoint uses the same
bootstrap of matched starts. The two twelve-start blocks are also reported
separately. Intervals condition on the panel, device and shared table costs.
"""
from math import fsum, isclose, isfinite
from numbers import Integral, Real
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scale"))
from stats_scale import CLOCKS, _arm, _require

ARMS = ("full", "late", "schedule", "uniform", "single", "margin", "fixed", "move",
        "late_move", "old", "quota", "proxy")
STARTS = 24
BLOCK = 12
DRAWS = 20_000
SEED = 875013
QUANTILES = (0.001, 0.999)


def _validate(records):
    _require(set(records) == set(ARMS), "Missing or unexpected strategy")
    _require(all(len(rows) == STARTS for rows in records.values()), "Incomplete starts")
    full = records["full"]
    _require(len({r["seed"] for r in full}) == STARTS, "Repeated seed")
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


def _contrast(x, y, sampled_x, sampled_y, endpoint):
    """Percent saving by x versus y. Exclude and count zero-hit resamples."""
    def point(span):
        hx, hy = x[endpoint, span].sum(), y[endpoint, span].sum()
        if not hx or not hy:
            return None
        left = x[0, span].sum() / hx
        right = y[0, span].sum() / hy
        return float(100 * (1 - left / right))

    valid = (sampled_x[endpoint] > 0) & (sampled_y[endpoint] > 0)
    interval = [None, None]
    if valid.any():
        left = sampled_x[0, valid] / sampled_x[endpoint, valid]
        right = sampled_y[0, valid] / sampled_y[endpoint, valid]
        interval = np.quantile(100 * (1 - left / right), QUANTILES, method="linear").tolist()
    return dict(percent=point(slice(None)), ci998=interval, undefined=int((~valid).sum()),
                halves=[point(slice(0, BLOCK)), point(slice(BLOCK, STARTS))])


def _passes(comparison):
    lower = comparison["ci998"][0]
    return (comparison["percent"] is not None and comparison["percent"] >= 3
            and lower is not None and lower > 0)


def summarize(records):
    """Evaluate the nested Proxy gates and the separate Quota versus Old test."""
    _validate(records)
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, STARTS, size=(DRAWS, STARTS))
    arms, values, samples = {}, {}, {}
    for name in ARMS:
        arms[name], values[name] = _arm(records[name])
        samples[name] = np.stack([v[indices].sum(axis=1) for v in values[name]])

    def compare(x, y):
        args = values[x], values[y], samples[x], samples[y]
        return dict(**_contrast(*args, 1), strict=_contrast(*args, 2))

    proxy = {k: compare("proxy", k) for k in ARMS if k != "proxy"}
    quota = compare("quota", "old")
    eligible = (arms["full"]["verified"] >= 20
                and all(not a["mismatch"] and not a["invalid"] for a in arms.values())
                and all(arms[k]["first_differences"] == 0
                        for k in ("proxy", "fixed", "move", "old", "quota")))
    method = eligible and all(_passes(proxy[k]) for k in ("full", "uniform"))
    strongest = method and all(_passes(proxy[k])
                               for k in ("single", "margin", "fixed", "move", "old", "quota"))
    return dict(arms=arms, proxy_vs=proxy, quota_vs_old=quota, eligible=eligible,
                method=method, strongest=strongest,
                all=strongest and all(_passes(proxy[k]) for k in ("late", "late_move", "schedule")),
                quota_win=eligible and _passes(quota))
