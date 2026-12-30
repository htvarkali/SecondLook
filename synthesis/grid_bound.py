"""Dual certificates for any failure mixture on a specified physical grid."""

import argparse
import json
from fractions import Fraction as Q
from itertools import combinations
from math import ceil, comb
from pathlib import Path

from scipy.optimize import linprog
from spending import power

N = 6000
TASKS = (486, 117)
GRID = tuple(range(512, N, 512))
SCALE = 10**10


def powers(target):
    # All values are exact until taking outward integer bounds.
    return {n: [int(SCALE * power(N, target, k, n)) for k in range(target)] for n in GRID}


def coefficients(bounds, grid, target):
    # A[k,i]/SCALE bounds one-look rewards from below. b[k]/SCALE
    # bounds the free sequential reward on failure type k from above.
    A = []
    b = []
    for k in range(target):
        low = [bounds[n][k] for n in grid]
        A.append([(N - n) * x for n, x in zip(grid, low, strict=True)])
        b.append(
            sum(
                (r - n) * min(SCALE, x + 1)
                for n, r, x in zip(grid, grid[1:] + (N,), low, strict=True)
            )
        )
    return A, b


def grid_list():
    yield from combinations(GRID, 3)
    yield GRID


def valid(A, b, ticks):
    return all(
        sum(x * y for x, y in zip(row, ticks, strict=True)) >= rhs * SCALE
        for row, rhs in zip(A, b, strict=True)
    )


def build(A, b):
    # The floating solver is a proposal only. Verify all inequalities with integers.
    prices = linprog(
        [1] * len(A[0]),
        A_ub=[[-x / (N * SCALE) for x in row] for row in A],
        b_ub=[-y / (N * SCALE) for y in b],
        method="highs",
    )
    if not prices.success:
        raise ArithmeticError("LP not solved")
    ticks = [max(0, ceil(v * SCALE)) for v in prices.x]
    shortfall = max(
        0,
        max(
            (rhs * SCALE - sum(x * y for x, y in zip(row, ticks, strict=True)) + row[0] - 1)
            // row[0]
            for row, rhs in zip(A, b, strict=True)
        ),
    )
    ticks[0] += shortfall
    if not valid(A, b, ticks):
        raise ArithmeticError("Certificate generation failed")
    return ticks


def table(certificates=None):
    fits = {}
    summaries = []
    if certificates is not None and set(certificates) != set(map(str, TASKS)):
        raise ValueError("Unexpected task roster")
    for target in TASKS:
        bounds = powers(target)
        fits[str(target)] = []
        if certificates is not None and len(certificates[str(target)]) != 1 + comb(len(GRID), 3):
            raise ValueError("Incomplete grid roster")
        by_size = {3: [], len(GRID): []}
        for i, grid in enumerate(grid_list()):
            A, b = coefficients(bounds, grid, target)
            if certificates is None:
                ticks = build(A, b)
            else:
                row = certificates[str(target)][i]
                ticks = row["ticks"]
                if (
                    tuple(row["grid"]) != grid
                    or len(ticks) != len(grid)
                    or not all(type(t) == int and t >= 0 for t in ticks)
                    or not valid(A, b, ticks)
                ):
                    raise ValueError("Invalid dual witness")
            fits[str(target)].append(dict(grid=grid, ticks=ticks))
            by_size[len(grid)].append((sum(ticks), grid))
        for d, values in by_size.items():
            ticks, grid = max(values)
            upper = ceil(Q(ticks * 100000, SCALE)) / 100000
            summaries.append((target, d, len(values), upper, grid))
    return fits, summaries


def report(summaries):
    print(r"""# A numerical bound at 1% risk on the actual prefix grid

For a panel of 6,000 images, charge exactly one unit per scored image. Intermediate decisions cost nothing. The allowed lengths are 512, 1,024, …, 5,632. Fix the target and a subset of these lengths. For each **distribution of failing counts** from zero through target minus one, one common policy serves all those counts. The denominator is the largest expected saving from a single look with its own 1% level. The numerator grants all sequential stopping rules at that level on the same subset.

| Target | Looks | Grids certified | Universal factor | Certified factor at most | Grid with largest certificate |
|---:|---:|---:|---:|---:|---|""")
    for target, d, count, upper, grid in summaries:
        generic = d - (d - 1) * 0.01 ** (1 / (d - 1))
        print(
            f"| {target} | {d} | {count} | {generic:.5f} | {upper:.5f} | {', '.join(map(str, grid)) if d == 3 else 'All'} |"
        )
    print(r"""
Each row reports the largest certified **upper bound**, rounded upward, across the grids considered. It is not a measured ratio, a tightness assertion or a bound for arbitrary observation lengths. Since a shared one-look budget can only improve the denominator, the same ceiling covers that comparison. The absolute difference in time may be small even when the ratio is large.

## Why a finite certificate covers all mixtures

For grid lengths $n_i$ put $g_i=N-n_i$, $g_{d+1}=0$. Let $P_{ki}$ be the exact best power at count $k$ of a test at length $n_i$, including a randomized boundary. Its lower-tail rule is simultaneously best for all failures. As shown in the [sequential proof](SPENDING.md), the best sequential reward at a given failure cannot exceed $b_k=\sum_i(g_i-g_{i+1})P_{ki}$. Write $A_{ki}=g_iP_{ki}$. Find nonnegative $u_i$ satisfying

$$
\sum_i A_{ki} u_i\ge b_k \quad\text{for every }0\le k<T.
$$

For any mixture $w$, multiply by $w_k$ and sum. The right side bounds the sequential reward from above. The left side is at most $\sum_i u_i$ times the best single-look reward since each $\sum_k w_k A_{ki}$ is at most that optimum. This proves the factor without estimating the failure distribution.

The [solver](grid_bound.py) uses floating-point linear programming to suggest weights. The verifier recomputes hypergeometric powers as fractions, rounds each power down in the matrix and up on the right at resolution $10^{-10}$, and checks all inequalities by integer arithmetic using the [stored weights](grid_bound.json). Run with no arguments to verify and regenerate this table. Use --fit only to generate a separate candidate certificate. Neither the optimizer nor the rounding of its proposal is trusted for validity.""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", action="store_true")
    if p.parse_args().fit:
        print(json.dumps(table()[0], indent=2, sort_keys=True))
    else:
        report(table(json.loads(Path(__file__).with_suffix(".json").read_text()))[1])
