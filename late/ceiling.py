"""Exploratory ceilings for correctness-only screening on the late grid."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import hypergeom


def _bridge(n, m, target):
    """P(X_n=x | X_m=y), common to both populations given y successes."""
    x = np.arange(min(n, target) + 1)[:, None]
    y = np.arange(min(m, target) + 1)[None, :]
    log_fact = gammaln(np.arange(m + 1) + 1.0)

    def log_choose(size, counts):
        ok = (0 <= counts) & (counts <= size)
        k = counts.clip(0, size)
        return np.where(ok, log_fact[size] - log_fact[k] - log_fact[size - k], -np.inf)

    weights = log_choose(n, x) + log_choose(m - n, y - x)
    weights = np.exp(weights - weights.max(axis=0))
    return weights / weights.sum(axis=0)


def bounds(size, target, counts, batch=512, alpha=0.01):
    """Return Neyman–Pearson and nested stopping upper bounds for each K < T."""
    ks = np.asarray(counts)
    if not (
        0 < alpha < 1
        and 0 < target <= size
        and batch > 0
        and ks.ndim == 1
        and ks.size
        and ks.dtype.kind in "iu"
        and np.all((0 <= ks) & (ks < target))
    ):
        raise ValueError("Invalid failed counts or design")
    envelope = np.zeros(len(ks))
    penalty = np.zeros(len(ks))
    grid = list(range(0, size, batch))
    tables = []
    for n in grid:
        x = np.arange(min(n, target) + 1)
        null = hypergeom.pmf(x, size, target, n)
        alt = hypergeom.pmf(x[:, None], size, ks[None, :], n)
        tables.append((null, alt))
        j = np.searchsorted(np.cumsum(null), alpha)
        r = (alpha - null[:j].sum()) / null[j]
        width = min(batch, size - n)
        envelope += width * (alt[:j].sum(axis=0) + r * alt[j])
        penalty += width * alt[j] / null[j]

    values = None
    for n, (null, alt) in reversed(list(zip(grid, tables))):
        stop = (size - n) * alt - null[:, None] * penalty
        wait = 0 if values is None else _bridge(n, n + batch, target) @ values
        values = np.maximum(stop, wait)
    nested = alpha * penalty + values[0]
    if np.any(nested > envelope + 1e-7 * size):
        raise ArithmeticError("Unexpected loss of precision")
    return envelope, np.minimum(envelope, nested)


def summarize(counts, target, prefix, cutoff, size=6000, batch=512, alpha=0.01):
    """Input is the flattened full-count sequence from already audited tail rows."""
    if not counts or any(type(k) is not int or not 0 <= k <= size for k in counts):
        raise ValueError("Expected full panel counts")
    if not (
        0 < target <= size
        and 0 < alpha < 1
        and prefix in range(batch, size, batch)
        and -1 <= cutoff < prefix
        and hypergeom.cdf(cutoff, size, target, prefix) <= alpha + 1e-13
    ):
        raise ValueError("Invalid screen")
    failures = Counter(k for k in counts if k < target)
    hits = len(counts) - sum(failures.values())
    capacity = size * len(counts)
    credit = size * alpha * hits
    simple = nested = credit
    if failures:
        np_limit, dp_limit = bounds(size, target, list(failures), batch, alpha)
        simple += float(np_limit @ list(failures.values()))
        nested += float(dp_limit @ list(failures.values()))

    # Analytical expectation over an independent uniform ordering, including misses.
    saved = (size - prefix) * hypergeom.cdf(cutoff, size, counts, prefix)
    hit_mask = np.asarray(counts) >= target
    return {
        "checks": len(counts),
        "hits": hits,
        "tail_images": capacity,
        "fitted_expected_images_saved_on_failures": float(saved[~hit_mask].sum()),
        "fitted_expected_images_saved_through_first_hits": float(saved.sum()),
        "np_upper_images": simple,
        "dp_upper_images": nested,
        "dp_upper_pct": 100 * nested / capacity,
    }


def diagnose(rows, policies):
    """Requires the experiment's independent audit, without importing the trainer."""
    from verify import audit

    if not audit(rows, policies)["passed"]:
        raise ValueError("Conflicting observations")
    results = {}
    for task, p in policies.items():
        counts = [
            check["count"]
            for row in rows
            if row["task"] == task and row["arm"] == "tail"
            for check in row["checks"]
        ]
        results[task] = summarize(counts, p["target"], p["prefix"], p["cutoff"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.attempts.read_bytes().splitlines()]
    print(
        json.dumps(diagnose(rows, json.loads(args.policy.read_bytes())), indent=2, allow_nan=False)
    )
