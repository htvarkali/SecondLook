"""Independent small-panel LP for adaptive validation with a cost per extra read.

Use a reference population with K uniform from 0 through N. Equivalently, draw
a uniform success probability and then N independent bits conditional on it.
Every prefix count x at length n has probability 1/(n+1). The LP variables
are joint probabilities of reaching (n,x) and choosing each action under this
reference. Conditional on x, the arrangement of the prefix is uniform for
every K. Reweighting each action by (n+1) P_K(X_n=x) therefore recovers its
probability under K, even if the path to that action involved earlier reads.
Any feasible flow is implemented by normalizing the action masses per state.

This dense floating-point cross-check is intended for toy panels only.
Use the rational bounds in frontier.py for certified comparisons.
"""

from fractions import Fraction
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.optimize import linprog


def transition(n, x, m):
    """Distribution of y at m>n under the Beta(x+1,n-x+1) posterior."""
    gap = m - n
    denominator = comb(m + 1, gap)
    for z in range(gap + 1):
        yield x + z, comb(x + z, z) * comb(m - x - z, gap - z) / denominator


def solve(
    size,
    target,
    grid,
    counts,
    fee,
    penalty,
    limit=Fraction(1, 100),
    *,
    restricted=False,
    target_only=False,
):
    """Optimize mean net savings per checkpoint and report risks in K=T,...,N order.

    restricted applies CAP.md's count bound. target_only drops all constraints
    except the one at T and is only a relaxation when restricted is false.
    """
    grid, counts = list(grid), list(counts)
    lengths = [0, *grid]
    if not all(
        isinstance(v, Integral) and not isinstance(v, bool) for v in (size, target, *grid, *counts)
    ):
        raise ValueError("Expected integer panel sizes and counts")
    if not (
        0 < target < size
        and counts
        and 0 <= min(counts) <= max(counts) <= size
        and all(a < b for a, b in zip(lengths, [*grid, size], strict=True))
        and all(
            isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(float(v))
            for v in (fee, penalty, limit)
        )
        and 0 <= fee <= penalty
        and 0 < limit < 1
    ):
        raise ValueError("Invalid panel, grid, charges or risk limit")

    states = [(n, x) for n in lengths for x in range(n + 1)]
    index = {s: i for i, s in enumerate(states)}
    # A destination of size finishes the panel. A destination of -1 rejects.
    actions = []
    for n, x in states:
        actions.extend((n, x, m) for m in [*grid, size] if m > n)
        if n and (not restricted or (size + 1) * x <= n * (target + 1)):
            actions.append((n, x, -1))

    # Prevent accidentally allocating a dense LP on the full 6,000-image panel.
    entries = (len(states) + size + 1 - target) * len(actions)
    if entries * 8 > 256 * 1024**2:
        raise ValueError("Dense LP matrices exceed 256 MiB. Use a small panel.")

    weights = np.bincount(counts, minlength=size + 1) / len(counts)
    balance = np.zeros((len(states), len(actions)))
    supply = np.zeros(len(states))
    supply[0] = 1
    risk = np.zeros((size + 1 - target, len(actions)))
    # Columns track omitted failure images, extra reads, and missed hits.
    outcomes = np.zeros((len(actions), 3))
    for j, (n, x, m) in enumerate(actions):
        balance[index[n, x], j] = 1
        likelihood = np.array(
            [(n + 1) * comb(k, x) * comb(size - k, n - x) / comb(size, n) for k in range(size + 1)]
        )
        if m == -1:
            risk[:, j] = likelihood[target:]
            outcomes[j, 0] = (size - n) * (weights[:target] @ likelihood[:target])
            outcomes[j, 2] = weights[target:] @ likelihood[target:]
        else:
            # The first read is free relative to full verification. A new
            # read from a positive prefix costs one, including the final one.
            if n:
                outcomes[j, 1] = weights @ likelihood
            if m < size:
                for y, p in transition(n, x, m):
                    balance[index[m, y], j] -= p

    reward = outcomes @ np.array([1, -float(fee), -float(penalty)])
    constrained = risk[:1] if target_only else risk
    sol = linprog(
        -reward,
        A_ub=constrained,
        b_ub=np.full(len(constrained), float(limit)),
        A_eq=balance,
        b_eq=supply,
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    saved, reads, misses = sol.x @ outcomes
    return {
        "value": -sol.fun,
        "risks": tuple((risk @ sol.x).tolist()),
        "saved": float(saved),
        "extra_reads": float(reads),
        "misses": float(misses),
    }
