"""Synthetic, single-setting operating characteristics. Does not read the archive."""
from decimal import Decimal
from fractions import Fraction
from math import comb, log
import csv
import sys

import numpy as np

if __package__:
    from .pilot import D, MISS, T, batch_scores, refinement
else:
    from pilot import D, MISS, T, batch_scores, refinement

ALPHA, PRICE, TARGET = .05, 4, Fraction(17, 20)
SEED, TRIALS = 720041, 1024
SIZES = (64, 256, 512)
METHODS = {"paired": {}, "axes": {"directions": 1}, "cartesian": {"paired": False}}
BINARY = ((20, 20, 1), (MISS, 80, 0))
# Hit time, reference cost, reference success. A miss is only a category.
BINARY_LAWS = {
    "rare": (1, 49),
    "boundary": (54, 7),
    "near": (9, 1),
    "separated": (19, 1),
    "almost_sure": (99, 1),
}
# Preserve the same hit law. Change only how often the reference warns on misses.
MIXED = ((5, 5, 1), (55, 55, 1), (70, 70, 1), (MISS, 10, 0), (MISS, 80, 0))
MIXED_LAWS = {
    "mixed_warn_none": (10, 30, 35, 0, 25),
    "mixed_warn_some": (10, 30, 35, 12, 13),
    "mixed_warn_all": (10, 30, 35, 25, 0),
}


def oracle_ratio(rows, weights, h=PRICE):
    """Exact population truth via enumeration of delay thresholds, independent of bets."""
    baseline_cost = sum(c*p for (_, c, _), p in zip(rows, weights))
    baseline_wins = sum(s*p for (_, _, s), p in zip(rows, weights))
    if not baseline_cost or not baseline_wins:
        raise ValueError("Undefined population comparison")
    base = sum((min(x, T) + h*(x > T))*p for (x, _, _), p in zip(rows, weights))
    options = []
    for cutoff in range(T, D+1, 5):
        keep = [(x, p) for (x, _, _), p in zip(rows, weights) if x <= cutoff]
        wins = sum(p for x, p in keep)
        if wins:
            cost = base + sum(max(x-T, 0)*p for x, p in keep)
            options.append(Fraction(cost, wins))
    return min(options) * Fraction(baseline_wins, baseline_cost)


def hoeffding(rows, counts):
    """Level-alpha alternative using two one-sided Hoeffding bounds at the true ratio."""
    hit, cost, solved = np.asarray(rows).T
    n = counts.sum(axis=1)
    eta = np.sqrt(log(2/ALPHA)/(2*n))
    freq = counts/n[:, None]
    remainder = freq @ solved - eta
    eligible = remainder > 0
    upper = np.divide(freq @ cost + D*eta, remainder, out=np.zeros_like(eta), where=eligible)
    credit = float(TARGET)*upper
    base = freq @ (np.minimum(hit, T) + PRICE*(hit > T))
    gain = np.maximum(credit[:, None] - np.maximum(hit-T, 0), 0)*(hit <= D)
    residual = base - (freq*gain).sum(axis=1)
    return eligible & (residual > eta*(T+PRICE+credit))


def decisions(rows, counts):
    flags = {}
    n = counts[0].sum()
    if not np.all(counts.sum(axis=1) == n):
        raise ValueError("One common fixed sample size is required")
    for method, options in {"refined": refinement(n), **METHODS}.items():
        scores = batch_scores(rows, counts, h=PRICE, rho=float(TARGET), **options)
        if np.any(np.abs(scores - log(1/ALPHA)) < 1e-10):
            raise ArithmeticError("Threshold too close for an ordinary floating-point check")
        flags[method] = scores >= log(1/ALPHA)
    flags["hoeffding"] = hoeffding(rows, counts)
    return flags


def binomial_counts(n, weights):
    """Common-denominator binomial masses. Integer arithmetic avoids tail underflow."""
    a, b = weights
    return [comb(n, k)*a**k*b**(n-k) for k in range(n+1)]


def restricted_tail(n):
    """Binomial upper-tail rule assuming only BINARY can occur, including in future."""
    masses = binomial_counts(n, BINARY_LAWS["boundary"])
    tail, total = 0, sum(masses)
    flags = np.zeros(n+1, dtype=bool)
    for k in range(n, -1, -1):
        tail += masses[k]
        flags[k] = 20*tail <= total
    return flags


def exact_rate(masses, reject):
    return Fraction(sum(p for p, flag in zip(masses, reject) if flag), sum(masses))


def formatted(rate):
    if isinstance(rate, Fraction):
        return f"{Decimal(rate.numerator)/Decimal(rate.denominator):.10g}"
    return "" if rate is None else f"{rate:.10g}"


def validation():
    for n in SIZES:
        k = np.arange(n+1)
        flags = decisions(BINARY, np.column_stack((k, n-k)))
        flags["restricted_binomial"] = restricted_tail(n)
        for name, weights in BINARY_LAWS.items():
            truth = oracle_ratio(BINARY, weights)
            mass = binomial_counts(n, weights)
            rates = [exact_rate(mass, reject) for reject in flags.values()]
            yield name, n, truth, "enumerated", "", "", rates

        for j, (name, weights) in enumerate(MIXED_LAWS.items()):
            seed = SEED + 10*n + j
            rng = np.random.Generator(np.random.PCG64(seed))
            counts = rng.multinomial(n, np.array(weights)/sum(weights), size=TRIALS)
            flags = decisions(MIXED, counts)
            rates = [reject.mean() for reject in flags.values()] + [None]
            yield name, n, oracle_ratio(MIXED, weights), "simulation", seed, TRIALS, rates


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["law", "starts", "oracle_over_reference", "feasible", "source", "seed",
                  "trials", "refined", *METHODS, "hoeffding", "restricted_binomial"])
    for name, n, truth, source, seed, trials, rates in validation():
        out.writerow([name, n, str(truth), int(truth <= TARGET), source, seed, trials,
                      *map(formatted, rates)])
