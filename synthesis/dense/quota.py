"""Unit-price quota law and a batched implementation of the repair search.

See ../scale/REPAIR.md for the individual-query minimax result. The law does
not assert optimality with chunks, extra ranking information, or unknown drift.
"""
from bisect import bisect_right
from math import comb, lcm
from operator import index
import random

import numpy as np


def law(k, m, d):
    """Return integer cumulative masses for quotas 0 through d, total last.

    For a outside errors u_a*c_a = a*C(k,a)*C(m+1,a+1) is an integer.
    Likewise u_j*f_j = C(k,j-1)*C(m,j). Form all tails with the same
    denominator and subtract each from one, avoiding floating-point rounding.
    """
    k, m, d = map(index, (k, m, d))
    if k < 1 or m < 0 or not 0 <= d <= min(k, m):
        raise ValueError("Invalid group sizes or turnover bound")
    weights = moments = 0
    prefixes = []
    for a in range(d+1):
        choose = comb(k, a)
        weights += choose * comb(m, a)
        moments += a * choose * comb(m+1, a+1)
        if a < d:
            prefixes.append((weights, moments, choose * comb(m, a+1)))
    scale = lcm(*(term for _, _, term in prefixes))
    total = weights * scale
    cumulative = [total - (w*moments - y*weights) * (scale // term)
                  for w, y, term in prefixes]
    cumulative.append(total)
    if cumulative[0] < 0 or any(x > y for x, y in zip(cumulative, cumulative[1:])):
        raise ArithmeticError("Non-monotone quota distribution")
    return cumulative


def draw(cumulative, seed):
    """Sample the exact discrete law using a seed separate from the shuffles."""
    ticket = random.Random(index(seed)).randrange(cumulative[-1])
    return bisect_right(cumulative, ticket)


def blocks(old, n, j, seed, block=1024):
    """Yield distinct IDs and receive their current binary error arrays via send.

    Return the first K observed errors in physical read order, or None on a
    full pass. A batch reaching the outside quota counts all its errors before
    the switch. Under the same shuffles, this costs at most 2*(block-1) extra
    items over the individual search. At most block-1 items carry past the
    quota, then at most block-1 past the last necessary error in the old group.
    If outside must resume, all old items were needed in both searches and the
    last necessary outside rank coincides, leaving only terminal overshoot.
    Extra early outside errors can also shorten a search. This is an item
    bound for one check, not a time bound across successive witness updates.
    """
    old = np.asarray(old)
    n, j, seed, block = map(index, (n, j, seed, block))
    k = old.size
    if (old.ndim != 1 or old.dtype.kind not in "iu" or not 1 <= k <= n
            or not 0 <= j <= min(k, n-k) or block < 1
            or old.min() < 0 or old.max() >= n):
        raise ValueError("Invalid old group, population, quota or chunk size")
    old = old.astype(np.intp, copy=False)
    mask = np.ones(n, dtype=bool)
    mask[old] = False
    outside = np.flatnonzero(mask)
    if len(outside) != n-k:
        raise ValueError("Old witnesses must be distinct")
    rng = np.random.Generator(np.random.PCG64(seed))
    inside = rng.permutation(old)
    rng.shuffle(outside)

    witnesses = np.empty(k, dtype=np.intp)
    found = used = 0
    for stage in range(3):
        group = inside if stage == 1 else outside[used:]
        for start in range(0, len(group), block):
            if stage == 0 and found >= j:
                break
            ids = group[start:start+block]
            bits = np.asarray((yield ids))
            if (bits.shape != ids.shape or bits.dtype.kind not in "biu"
                    or bits.min() < 0 or bits.max() > 1):
                raise ValueError("Expected one current binary observation per ID")
            if stage == 0:
                used += len(ids)
            hits = ids[np.flatnonzero(bits)[:k-found]]
            witnesses[found:found+len(hits)] = hits
            found += len(hits)
            if found == k:
                return witnesses
    return None
