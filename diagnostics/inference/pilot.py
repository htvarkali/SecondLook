"""Exploratory calculations on the public wave-0 archive. No training or network."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
from math import isqrt
import sys

import numpy as np

D, T = 80, 10
MISS = D + 5  # A category, never an observed hit at 85.
GRID = tuple(range(0, D+1, 5)) + (MISS,)
SHA256 = "61e3741dce354d5686d2fb039dc740ff9c52982455a3b85edfb6776a68b700d1"
ARCHIVE = Path(__file__).resolve().parents[2] / "extensions/results/wave-0/decisions.csv"
STAKES = (.05, .15, .35, .60, .85, .97)


def support():
    """Logical possibilities for a fixed unpaid policy acting at 10, including unseen cases."""
    rows = set()
    for hit in GRID:
        if hit <= T:
            rows.add((hit, hit, 1))
        else:
            for cutoff in range(T, D+1, 5):
                rows.add((hit, min(hit, cutoff), int(hit <= cutoff)))
    return sorted(rows)


def load(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the published wave-0 decisions.csv")
    groups = defaultdict(Counter)
    seen = set()
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["method"], row["split"], row["forest_seed"]
            if key != ("TimeCheap", "test", "0"):
                continue
            if row["seed"] in seen or not float(row["cost"]).is_integer():
                raise ValueError("Unexpected duplicate or nonintegral reference cost")
            seen.add(row["seed"])
            outcome = int(row["hit"] or MISS), int(float(row["cost"])), int(row["success"])
            groups[row["cell"]][outcome] += 1
    if len(groups) != 8 or any(sum(g.values()) != 256 for g in groups.values()):
        raise ValueError("Incomplete recorded reference sample")
    return groups


def terms(rows, u, h, rho, t=T):
    """Oracle and reference scores, scaled to a closed nuisance interval."""
    hit, cost, solved = np.asarray(rows, dtype=float).T
    w = (1-u)/D
    base = (np.minimum(t, hit) + h*(hit > t))*w
    gain = np.maximum(0, rho*u - np.maximum(0, hit-t)*w)
    return base - np.where(hit <= D, gain, 0), u*solved - w*cost


def score(group, h=4, rho=.85, m=128, directions=32, t=T, paired=True):
    """Return the natural log of the conservative cell statistic."""
    if any(n <= 0 for n in group.values()):
        raise ValueError("Expected strictly positive group counts")
    observed = sorted(group)
    counts = [[group[row] for row in observed]]
    return float(batch_scores(observed, counts, h, rho, m, directions, t, paired)[0])


def refinement(n):
    """A deterministic schedule for fixed sample size n, before looking at outcomes."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Expected a positive sample size")
    sqrt_n = isqrt(int(n)-1) + 1
    root4_n = isqrt(isqrt(int(n)-1)) + 1
    return {"m": 8*sqrt_n, "stakes": STAKES + (.125/root4_n,)}


def refined_score(group, h=4, rho=.85, t=T):
    """Consistent variant for a predeclared sample size. Returns log e-value."""
    observed = sorted(group)
    counts = [[group[row] for row in observed]]
    if any(n <= 0 for n in group.values()):
        raise ValueError("Expected strictly positive group counts")
    return float(batch_scores(observed, counts, h=h, rho=rho, t=t, **refinement(sum(group.values())))[0])


def batch_scores(observed, counts, h=4, rho=.85, m=128, directions=32, t=T,
                 paired=True, stakes=STAKES):
    """Compute log scores for synthetic frequency tables on a shared alphabet.

    Rows of counts index experiments. The alphabet here is for evaluation only.
    Risk is always priced against the full support, including unobserved states.
    """
    rows = support()
    if not len(observed) or not set(observed) <= set(rows) or len(set(observed)) != len(observed):
        raise ValueError("Expected distinct admissible observations")
    counts = np.asarray(counts)
    if (counts.ndim != 2 or counts.shape[1] != len(observed) or not counts.shape[0]
            or counts.dtype.kind not in "iu" or (counts < 0).any()
            or not (counts > 0).any(axis=1).all()):
        raise ValueError("Require nonnegative integer frequencies and nonempty samples")
    if not (0 < rho <= 1 and np.isfinite(h) and h >= 0 and t in GRID[1:-2]
            and all(isinstance(k, (int, np.integer)) and k >= 1 for k in (m, directions))):
        raise ValueError("Invalid settings")
    counts = counts.astype(float)
    theta = np.linspace(0, 1, directions+1)[None, :]
    stakes = np.asarray(stakes, dtype=float)
    if stakes.ndim != 1 or not stakes.size or not ((0 < stakes) & (stakes < 1)).all():
        raise ValueError("Each fixed stake must be strictly between zero and one")
    stakes = stakes[None, None, :]
    grid = np.linspace(0, 1, m+1)

    def projections(events, u, cartesian=False):
        x, y = terms(events, u, h, rho, t)
        if cartesian:
            # Remove the logical support restriction only when pricing risk.
            x, y = np.array([min(x)]), np.array([min(y)])
        return x[:, None]*(1-theta) + y[:, None]*theta

    def endpoint(u):
        return projections(rows, u, not paired).min(axis=0), projections(observed, u)

    def log_capital(values, norm):
        ratios = values / norm
        logs = np.log1p(ratios[:, :, None]*stakes)
        return counts @ logs.reshape(len(observed), -1)

    last_min, last_values = endpoint(grid[0])
    result = np.inf
    for u in grid[1:]:
        next_min, next_values = endpoint(u)
        norm = np.maximum(1e-5, -np.minimum(last_min, next_min))
        # Minimize each component BEFORE averaging. A mixture need not be log-concave.
        low = np.minimum(log_capital(last_values, norm), log_capital(next_values, norm))
        peak = low.max(axis=1, keepdims=True)
        mixture = peak[:, 0] + np.log(np.exp(low - peak).mean(axis=1))
        result = np.minimum(result, mixture)
        last_min, last_values = next_min, next_values
    if not np.isfinite(result).all():
        raise ArithmeticError("Cannot resolve score at this precision")
    return result


def six_smallest(log_scores):
    """Log of the mean of the six smallest positive values."""
    if np.shape(log_scores) != (8,) or not np.isfinite(log_scores).all():
        raise ValueError("The fixed design has eight cells")
    return float(np.logaddexp.reduce(np.sort(log_scores)[:6]) - np.log(6))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("decisions", nargs="?", type=Path,
                     default=ARCHIVE)
    args = cli.parse_args()
    groups = load(args.decisions)
    families = {
        "free": dict(h=0), "paid": {}, "separate_axes": dict(directions=1),
        "cartesian_support": dict(paired=False),
    }
    print("Exploratory log scores only. No confirmatory inference.", file=sys.stderr)
    print("cell", *families, "any_of_5_10_15", sep=",")
    results = []
    for cell, g in sorted(groups.items()):
        values = [score(g, **kw) for kw in families.values()]
        values.append(min(score(g, t=5), values[1], score(g, t=15)))
        print(cell, *(f"{x:.6f}" for x in values), sep=",")
        results.append(values)
    totals = [six_smallest(col) for col in zip(*results)]
    print("aggregate_log", *(f"{x:.6f}" for x in totals), sep=",")


if __name__ == "__main__":
    main()
