"""Stable failure witnesses and exact empirical optimization of batch boundaries."""
from fractions import Fraction
from operator import index

import numpy as np


def promote(order, errors, allowance):
    """Move the first allowance + 1 current errors to the front, stably.

    The caller supplies a permutation of item IDs. Only errors observed in the
    prefix of this permutation are required. Neither input is modified.
    """
    ids = np.asarray(order)
    bits = np.asarray(errors)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected a vector of integer item IDs")
    if bits.ndim != 1 or bits.size > ids.size or bits.dtype.kind not in "biu":
        raise ValueError("Expected a binary prefix no longer than the permutation")
    k = index(allowance) + 1
    if k < 1 or k > bits.size:
        raise ValueError("The prefix cannot certify failure")
    if bits.dtype.kind != "b" and (bits.min() < 0 or bits.max() > 1):
        raise ValueError("Errors must be zero or one")
    witnesses = np.flatnonzero(bits)[:k]
    if witnesses.size < k:
        raise ValueError("Too few current errors to certify failure")
    end = int(witnesses[-1]) + 1
    updated = ids.copy()
    updated[:k] = ids[witnesses]
    updated[k:end] = ids[:end][bits[:end] == 0]
    return updated


def optimize(first, tariff):
    """Optimize one common partition for a regular grid from development data.

    first contains the 1-based decisive rank, using N for both a pass and a
    rejection at the last item. tariff maps each positive grid length to its
    incremental nanosecond price. Ties prefer fewer visits, then earlier cuts.
    """
    prices = {}
    for length, value in tariff.items():
        size = index(length)
        if size <= 0 or not np.isfinite(value) or value < 0:
            raise ValueError("Lengths must be positive and prices finite and nonnegative")
        prices[size] = (Fraction(int(value)) if isinstance(value, (int, np.integer))
                        else Fraction.from_float(float(value)))
    grid = sorted(prices)
    if not grid or any(n != i * grid[0] for i, n in enumerate(grid, 1)):
        raise ValueError("Expected a complete regular grid")
    n = grid[-1]
    ranks = np.asarray(first)
    if (ranks.ndim != 1 or not ranks.size or ranks.dtype.kind not in "iu"
            or ranks.min() < 1 or ranks.max() > n):
        raise ValueError("Expected nonempty 1-based decisive ranks in the panel")
    reach = {u: int(np.count_nonzero(ranks > u)) for u in [0, *grid[:-1]]}
    # Each state holds the cost over all checkpoints, visit count and end points.
    # Exact arithmetic on the entered prices makes tie-breaking path-independent.
    best = {0: (Fraction(0), 0, ())}
    for v in grid:
        best[v] = min((cost + reach[u] * prices[v-u], count + 1, ends + (v,))
                      for u, (cost, count, ends) in best.items())
    total, _, ends = best[n]
    return dict(lengths=list(ends[:-1]), mean_ns=float(total / len(ranks)))
