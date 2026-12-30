"""Revisit known positives, then screen a fresh simple random sample of the complement."""

from functools import lru_cache
from math import comb

import numpy as np

N = 6000
PREFIX = 3584


def cutoff(population, needed, draws):
    """Largest x with P(X <= x) <= 1/100, by counting placements of successes."""
    if not 0 <= draws <= population or not 0 <= needed <= population:
        raise ValueError("Invalid population")
    if needed == 0:
        return -1
    k = max(0, needed + draws - population)
    mass = comb(draws, k) * comb(population - draws, needed - k)
    total = comb(population, needed)
    partial = mass
    while 100 * partial <= total:
        mass = (mass * (draws - k) * (needed - k)) // (
            (k + 1) * (population - draws - needed + k + 1)
        )
        partial += mass
        k += 1
    return k - 1


@lru_cache(None)
def limits(target):
    return (
        cutoff(N, target, PREFIX),
        tuple(cutoff(N - target, target - c, PREFIX - target) for c in range(target + 1)),
    )


def arrange(random_order, previous, target):
    """Pad the previous positives to target with fresh random IDs, independent of current scores."""
    if previous is None:
        return random_order
    if len(previous) >= target:
        raise ValueError("No next check after a hit")
    keep = np.ones(N, dtype=bool)
    keep[previous] = False
    return np.concatenate((previous, random_order[keep[random_order]]))


def reject(bits, target, use_census):
    plain, conditional = limits(target)
    if use_census:
        c = int(bits[:target].sum())
        return int(bits[target:PREFIX].sum()) <= conditional[c]
    return int(bits[:PREFIX].sum()) <= plain
