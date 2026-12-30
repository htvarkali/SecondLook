"""Fit adaptive checkpoints on development counts and certify an exact optimality gap.

Search is numerical. Checks of the returned policy, its risk and a dual upper bound
use integers and fractions only. The bound permits all intermediate counts x<T.
"""

from collections import Counter
from fractions import Fraction
from math import comb, lcm
import numpy as np
from scipy.special import gammaln
from scipy.stats import hypergeom

from jump import _bridge, _masses

ALPHA = Fraction(1, 100)


def validate(size, target, grid, counts, fee, penalty):
    if not all(type(x) is int for x in [size, target, fee, penalty, *counts, *grid]):
        raise ValueError("Expected integer parameters")
    if not (
        0 < target <= size
        and counts
        and min(counts) >= 0
        and max(counts) <= size
        and grid
        and all(a < b for a, b in zip([0, *grid], [*grid, size]))
        and 0 <= fee <= penalty
    ):
        raise ValueError("Bad counts, grid or prices")


def rational(x):
    return type(x) in (int, Fraction) and type(x.numerator) is int and type(x.denominator) is int


def caps(size, target, grid):
    return [-1] + [min(target - 1, n * (target + 1) // (size + 1)) for n in grid]


def model(size, target, grid, counts, fee, penalty):
    n = [0, *grid]
    labels, freq = np.unique(counts, return_counts=True)
    lf = gammaln(np.arange(n[-1] + 1) + 1.0)
    bound = caps(size, target, grid)
    rows = []
    for i, k in enumerate(n):
        x = np.arange(min(k + 1, target))
        fail, hit = _masses(size, target, k, x, labels, freq)
        charge = fee * (fail + hit) / len(counts)
        reject = ((size - k) * fail - penalty * hit) / len(counts) + charge
        null = hypergeom.pmf(x, size, target, k)
        bridge = None
        if i < len(grid):
            bridge = _bridge(k, n[i + 1], len(x), min(target, n[i + 1] + 1), lf)
        rows.append((reject, charge, null, bound[i], bridge))
    return rows


def oracle(rows, price):
    # Propagate the unnormalized penalized score and the rejection probability at T.
    future = None
    policy = []
    for i in reversed(range(len(rows))):
        reject, charge, null, limit, bridge = rows[i]
        width = len(null)
        options = np.zeros((width, 2 + len(policy), 2))
        options[:, 0, 0] = reject - price * null
        options[:, 0, 1] = null
        options[limit + 1 :, 0, 0] = -np.inf
        if future is not None:
            projected = (bridge @ future.reshape(len(future), -1)).reshape(width, -1, 2)
            options[:, 2:] = projected
            options[:, 2:, 0] -= charge[:, None]
        pick = options[:, :, 0].argmax(axis=1)
        policy.append(np.where(pick < 2, pick - 1, pick + i - 1).tolist())
        best = options[np.arange(width), pick]
        if i:
            future = (
                best[:, None, :]
                if future is None
                else np.concatenate([best[:, None, :], projected], axis=1)
            )
    return policy[::-1], float(best[0, 1])


def coefficients(n, highest):
    out = [1]
    for k in range(min(highest, n)):
        out.append(out[-1] * (n - k) // (k + 1))
    return out


def masses(size, target, grid, counts):
    # One prefix string of count x contributes C(N-n,k-x)/C(N,k).
    # All denominators divide a single integer, independent of policy and stage.
    validate(size, target, grid, counts, 0, 0)
    freq = Counter(counts)
    den = {k: comb(size, k) for k in set(freq) | {target}}
    scale = lcm(*den.values())
    layers = []
    for n in [0, *grid]:
        width = min(target, n + 1)
        coeff = coefficients(size - n, max(den))
        fail, hit, null = ([0] * width for _ in range(3))
        for k, z in den.items():
            factor = scale // z
            mass = hit if k >= target else fail
            for x in range(max(0, k - (size - n)), min(k + 1, width)):
                weight = factor * coeff[k - x]
                mass[x] += freq[k] * weight
                if k == target:
                    null[x] = weight
        layers.append((fail, hit, null))
    return scale, layers


def objective(size, target, grid, counts, fee, penalty, weights, policy):
    """Exact forward survival calculation with an explicit legality check."""
    validate(size, target, grid, counts, fee, penalty)
    scale, layers = weights
    n = [0, *grid]
    bound = caps(size, target, grid)
    reach = [[0] * min(k + 1, target) for k in n]
    reach[0][0] = 1
    if len(policy) != len(n):
        raise ValueError("Missing stages")
    saved = extra = misses = risk = 0
    for i, row in enumerate(policy):
        fail, hit, null = layers[i]
        if len(row) != len(fail):
            raise ValueError("Missing states")
        binoms = {}
        for x, j in enumerate(row):
            if type(j) is not int:
                raise ValueError("Expected integer policy")
            r = reach[i][x]
            if j == -1:
                if x > bound[i]:
                    raise ValueError("Outside monotone likelihood region")
                saved += r * (size - n[i]) * fail[x]
                extra -= r * (fail[x] + hit[x])
                misses += r * hit[x]
                risk += r * null[x]
            elif j != 0:
                if not i < j < len(n):
                    raise ValueError("Invalid destination")
                if r:
                    extra += r * (fail[x] + hit[x])
                    if j not in binoms:
                        binoms[j] = coefficients(n[j] - n[i], target - 1)
                    for z, a in enumerate(binoms[j][: len(reach[j]) - x]):
                        reach[j][x + z] += r * a
    value = Fraction(saved - fee * extra - penalty * misses, len(counts) * scale)
    if not 0 <= risk <= scale or min(extra, misses, saved) < 0:
        raise ArithmeticError("Infeasible counts")
    return value, Fraction(risk, scale)


def exact_upper(
    size, target, grid, counts, fee, penalty, weights, price, limit=ALPHA, restricted=False
):
    """Integer backward induction over all destinations, charging price at T only."""
    validate(size, target, grid, counts, fee, penalty)
    if not rational(limit) or not rational(price) or price < 0:
        raise ValueError("Negative multiplier")
    scale, layers = weights
    n = [0, *grid]
    bound = caps(size, target, grid)
    num, den = price.numerator, price.denominator
    later = []
    for i in reversed(range(len(n))):
        fail, hit, null = layers[i]
        cost = [den * fee * (a + b) for a, b in zip(fail, hit, strict=True)]
        stop = bound[i] if restricted or i == 0 else target - 1
        best = [
            max(0, den * ((size - n[i]) * a - penalty * b) + cost[x] - num * len(counts) * null[x])
            if x <= stop
            else 0
            for x, (a, b) in enumerate(zip(fail, hit, strict=True))
        ]
        for m, values in later:
            coeff = coefficients(m - n[i], target - 1)
            # Values outside the stored suffix are zero, including all x>=T.
            for x in range(min(len(best), len(values))):
                continued = sum(a * b for a, b in zip(coeff, values[x:])) - cost[x]
                best[x] = max(best[x], continued)
        while best and best[-1] == 0 and i:
            best.pop()
        later.append((n[i], best))
    return Fraction(best[0], den * scale * len(counts)) + price * limit


def certify(size, target, grid, counts, fee=250, penalty=6000, limit=ALPHA):
    validate(size, target, grid, counts, fee, penalty)
    if not rational(limit) or not 0 < limit < 1:
        raise ValueError("Use a rational risk budget")
    args = size, target, grid, counts, fee, penalty
    rows = model(*args)
    values = masses(*args[:4])
    unsafe, r = oracle(rows, 0)
    low, high = 0.0, float(2 * size / limit)
    safe = unsafe
    if r > float(limit):
        safe, _ = oracle(rows, high)
        for _ in range(44):
            mid = (low + high) / 2
            policy, r = oracle(rows, mid)
            if r > float(limit):
                unsafe, low = policy, mid
            else:
                safe, high = policy, mid
    u, p = objective(*args, values, safe)
    v, q = objective(*args, values, unsafe)
    if p > limit:
        raise ArithmeticError("Numerical search did not produce a safe policy")
    weight = Fraction(0) if q <= limit else (limit - p) / (q - p)
    if q <= limit and v > u:
        weight = Fraction(1)
    ticks = 2**32
    rate = Fraction(int(weight * ticks), ticks)
    actual = p + rate * (q - p)
    lower = u + rate * (v - u)
    price = Fraction(round(low * 2**24), 2**24)
    upper = exact_upper(*args, values, price, limit)
    if not (0 <= rate <= 1 and actual <= limit and lower <= upper):
        raise ArithmeticError("Certificate mismatch")
    return dict(
        safe=safe,
        other=unsafe,
        other_ticks=int(rate * ticks),
        ticks=ticks,
        bound_price=price,
        lower=lower,
        upper=upper,
        risk=actual,
    )
