"""Fit count thresholds for a development mixture. No timing or evaluation inputs."""

from fractions import Fraction
from math import comb

import numpy as np
from scipy.stats import hypergeom

from ceiling import _bridge

LEVEL = Fraction(1, 100)


def risk(size, target, grid, cuts):
    """Exact first-rejection probability at T via counts of binary strings."""
    prev, paths = 0, [1]
    for n, cut in zip(grid, cuts, strict=True):
        if not (prev < n < size and -1 <= cut < min(n + 1, target)):
            raise ValueError("Invalid prefix or boundary")
        width = n - prev
        coeff = [comb(width, i) for i in range(min(width, target) + 1)]
        new = [0] * (min(target, n) + 1)
        # Paths with too few successes to reach T have no null mass.
        for i, count in enumerate(paths):
            if count:
                for j in range(
                    max(0, cut + 1 - i, target - size + n - i), min(width, target - i) + 1
                ):
                    new[i + j] += count * coeff[j]
        paths, prev = new, n
    den = comb(size, target)
    kept = sum(x * comb(size - prev, target - i) for i, x in enumerate(paths))
    return Fraction(den - kept, den)


def model(size, target, grid, counts):
    if not (
        0 < target <= size
        and grid
        and list(grid) == sorted(set(grid))
        and 0 < grid[0] <= grid[-1] < size
        and len(counts)
        and min(counts) >= 0
        and max(counts) < target
    ):
        raise ValueError("Expected increasing proper prefixes and below-target observations")
    ks, freq = np.unique(counts, return_counts=True)
    result = []
    for i, n in enumerate(grid):
        x = np.arange(min(target, n) + 1)
        null = hypergeom.pmf(x, size, target, n)
        mixture = hypergeom.pmf(x[:, None], size, ks[None, :], n) @ (freq / freq.sum())
        bridge = _bridge(n, grid[i + 1], target) if i + 1 < len(grid) else None
        result.append((null, mixture * (size - n), bridge))
    return result


def solve(layers, target, price):
    # Column 0 is expected saving, 1 is size, 2 is the unrestricted
    # penalized value. Keep the latter as an independent numerical upper bound.
    v = None
    cuts = []
    for null, gain, bridge in reversed(layers):
        wait = bridge @ v if v is not None else np.zeros((len(null), 3))
        reward = gain - price * null
        diff = reward - (wait[:, 0] - price * wait[:, 1])
        # Threshold with greatest total advantage over continuing.
        cut = int(np.argmax(np.r_[0.0, np.cumsum(diff[:target])])) - 1
        if price == 0:
            cut = min(target, len(null)) - 1
        cuts.append(cut)
        v = wait.copy()
        v[: cut + 1, 0] = gain[: cut + 1]
        v[: cut + 1, 1] = null[: cut + 1]
        v[:, 2] = np.maximum(reward, wait[:, 2])
    saved, level, dual = v.sum(axis=0)
    return dict(cuts=cuts[::-1], saved=float(saved), level=float(level), dual=float(dual))


def fit(size, target, grid, counts, alpha=LEVEL):
    """Approximate the one-dimensional dual, certify both size and mixing by integers."""
    if not isinstance(alpha, Fraction) or not 0 < alpha < 1:
        raise ValueError("Use a rational risk in (0,1)")
    layers = model(size, target, grid, counts)
    a, b = 0.0, float(size / alpha * 2)
    best = float(size)
    unsafe = solve(layers, target, a)
    safe = solve(layers, target, b)
    for _ in range(52):
        price = (a + b) / 2
        policy = solve(layers, target, price)
        best = min(best, policy["dual"] + price * float(alpha))
        if policy["level"] > float(alpha):
            a, unsafe = price, policy
        else:
            b, safe = price, policy
    lo = risk(size, target, grid, safe["cuts"])
    hi = risk(size, target, grid, unsafe["cuts"])
    if lo > alpha:
        raise ArithmeticError("Numerical risk lower bracket failed")
    if hi <= alpha:
        mix = Fraction(1)
    else:
        mix = (alpha - lo) / (hi - lo)
    ticks = 2**32
    weight = int(mix * ticks)
    actual = lo + (hi - lo) * Fraction(weight, ticks)
    if actual > alpha:
        raise ArithmeticError("Exact risk exceeded")
    achieved = safe["saved"] + (unsafe["saved"] - safe["saved"]) * weight / ticks
    if abs(best - achieved) > 1e-5 * size:
        raise ArithmeticError("Large numerical duality gap")
    return dict(
        grid=list(grid),
        safe=safe["cuts"],
        other=unsafe["cuts"],
        other_ticks=weight,
        ticks=ticks,
        risk_at_target=float(actual),
        development_images_saved_per_failure=achieved,
        numerical_upper_per_failure=best,
    )


def expected(size, counts, rule, *, include_looks=False):
    """Gross expected savings and miss probabilities on a fixed list of panel counts."""
    if not len(counts):
        return tuple(np.zeros(0) for _ in range(3 if include_looks else 2))
    keys, ix = np.unique(counts, return_inverse=True)
    grid = rule["grid"]
    limit = max([*rule["safe"], *rule["other"], 0])
    gain = np.zeros(len(keys))
    prob = np.zeros(len(keys))
    w = rule["other_ticks"] / rule["ticks"]
    visits = np.zeros(len(keys))
    survival = np.ones((len(keys), 2))
    weights = np.array([1 - w, w])
    reached = np.ones((min(grid[0], limit) + 1, 2))
    for i, n in enumerate(grid):
        x = np.arange(len(reached))
        stop = x[:, None] <= np.array([rule["safe"][i], rule["other"][i]])
        active = np.array([rule["safe"][i], rule["other"][i]]) >= 0
        visits += survival @ (weights * active)
        events = hypergeom.pmf(x[:, None], size, keys[None, :], n).T @ (reached * stop)
        survival -= events
        mass = events @ weights
        prob += mass
        gain += (size - n) * mass
        if i + 1 < len(grid):
            reached = _bridge(n, grid[i + 1], limit).T @ (reached * ~stop)
    if include_looks:
        return gain[ix], prob[ix], visits[ix]
    return gain[ix], prob[ix]
