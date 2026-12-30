"""Exact marginal upper bounds and small-panel dynamic programs for free looks."""

import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from math import comb
from pathlib import Path

from frontier import LEVEL, partials


def power(N, T, K, n, a=LEVEL):
    """Best rejection probability on a failure at one fixed look."""
    if not 0 <= K < T < N or not 0 < n < N or not 0 < a < 1:
        raise ValueError("Bad panel or risk")
    lo, cdf = partials(N, T, n)
    limit = comb(N, T) * a
    i = next(j for j, x in enumerate(cdf) if x > limit)
    below = cdf[i - 1] if i else 0
    coin = Q(limit - below, cdf[i] - below)
    start, mass = partials(N, K, n)
    boundary = i + lo - start
    if boundary >= len(mass):
        return Q(1)
    before = mass[boundary - 1] if boundary else 0
    return (before + coin * (mass[boundary] - before)) / comb(N, K)


def margins(F, prices):
    # An optimistic bill. Ignore all extra waits and pay at most the
    # cheapest completion. Lower each exit price to its suffix minimum.
    m = min(F, min(c for r, c in prices.values()))
    last = 0
    values = {}
    for n, (r, c) in sorted(prices.items(), reverse=True):
        if min(r, c, F) < 0:
            raise ValueError("Negative cost")
        last = max(last, m - r)
        values[n] = last
    return m, dict(sorted(values.items()))


def marginal(N, T, K, savings, alpha=LEVEL):
    prev = 0
    total = Q(0)
    for n, s in sorted(savings.items(), reverse=True):
        if s < prev:
            raise ValueError("Rewards must be nonincreasing")
        if s > prev:
            total += (s - prev) * power(N, T, K, n, alpha)
        prev = s
    return total


def exact_free(N, T, K, savings, alpha=LEVEL):
    """Small instances. Intersect supporting lines until Bellman risks bracket alpha."""
    if not (0 <= K < T < N and 0 < alpha < 1 and savings and all(0 < n < N for n in savings)):
        raise ValueError("Bad inputs")
    stages = tuple(sorted(savings))
    if (
        list(savings[n] for n in stages) != sorted(savings.values(), reverse=True)
        or min(savings.values()) < 0
    ):
        raise ValueError("Bad rewards")

    def prob(k, n, x):
        return Q(comb(N - n, k - x), comb(N, k)) if 0 <= k - x <= N - n else Q(0)

    def best(lam):
        @lru_cache(None)
        def value(i, x):
            n = stages[i - 1] if i else 0
            gain = risk = Q(0)
            if i < len(stages):
                delta = stages[i] - n
                for j in range(delta + 1):
                    g, q = value(i + 1, x + j)
                    gain += comb(delta, j) * g
                    risk += comb(delta, j) * q
            if i:
                g = prob(K, n, x) * savings[n]
                q = prob(T, n, x)
                if (g - lam * q, -q) > (gain - lam * risk, -risk):
                    return g, q
            return gain, risk

        return value(0, 0)

    high = best(0)
    if high[1] <= alpha:
        return high[0]
    low = best((max(savings.values()) + 1) * comb(N, T))
    if low[1] != 0:
        raise ArithmeticError("Risk not bracketed")
    while True:
        lam = Q(high[0] - low[0], high[1] - low[1])
        g, q = best(lam)
        if g - lam * q == low[0] - lam * low[1]:
            return g + lam * (alpha - q)
        if q <= alpha:
            low = (g, q)
        else:
            high = (g, q)


def report(root):
    from estimate import price
    from replay_plain import audit, load_rows, policies

    groups, info = audit(load_rows(root / "plaincheck/results"), policies())
    if not info["passed"]:
        raise ValueError("Unexpected replay result")
    orig = json.loads((root / "plaincheck/grid_probe.json").read_bytes())["rows"]
    new = json.loads(Path(__file__).with_name("defer.json").read_bytes())["rows"]
    print("""# What if every intermediate decision were free?

We charge a single monotone lower price per exit and allow extra looks at no cost. A full check costs at least the cheapest completion, including direct. At a rejection we assume the bill is at least the smallest mean rejection price at that length or any larger length, clipped to the cheapest completion. These are explicit **model assumptions** using synthetic means. We have no hardware guarantee for those floors. The grid uses 11 lengths with ordering free. Eager and deferred use three lengths with permutation priced. All use fresh uniform observations, per-check risk 1% and the same 36 packed reference starts per task.

| Task | Model | Rejection lengths | One look | Any number of looks, upper bound | Perfect rejection, upper bound |
|---|---|---:|---:|---:|---:|""")
    for name, width, target in (("noisy100", 100, 486), ("tiny200", 200, 117)):
        rows = groups[name]["packed"]
        k = [x["count"] for r in rows for x in r["checks"]]
        W = sum(r["wall_ns"] for r in rows)
        failures = Counter(y for y in k if y < target)
        for tag in ("grid", "eager", "deferred"):
            old = tag == "grid"
            num = 12 if old else 13
            grid = range(512, 6000, 512) if old else (1536, 2560, 3584)
            f, pc = price(orig if old else new, tag, width, grid, num)
            m, s = margins(f, pc)
            if f * len(k) > num * W:
                raise ArithmeticError("Negative residual")
            base = len(k) * (f - m)
            maxgain = base + sum(failures.values()) * max(s.values())
            gain = base + sum(mult * marginal(6000, target, z, s) for z, mult in failures.items())
            from frontier import ceiling

            one = ceiling(6000, target, k, f, pc, W - Q(len(k) * f, num), num)["shared"]
            if not one <= 100 * gain / (W * num) <= 100 * maxgain / (W * num):
                raise ArithmeticError("Invalid nesting")
            print(
                f"| {name} | {tag} | {len(grid)} | {float(one):.4f}% | {float(100 * gain / (W * num)):.4f}% | {100 * maxgain / (W * num):.4f}% |"
            )
    print("""
All columns concern expected time per verified hit. The middle column sums the largest possible cumulative rejection probabilities at each deadline with nonnegative reward differences. Those best tests need not be jointly attainable. The last column gives every failure the earliest possible exit and every success the cheapest completion. All totals include failed checks and use a common training residual per price scenario. See the [argument](SPENDING.md) and [one-look calculation](BOUNDS.md).""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    report(p.parse_args().root)
