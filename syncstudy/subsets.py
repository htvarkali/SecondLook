"""Exact-in-model enumeration of fixed subsets of a certified validation grid.

Bit zero denotes the earliest prefix. A cutoff of -1 disables its stage, so
setting its bit merely duplicates a mask. Fixed masks omit disabled looks.
The only adaptive bypass is when the already observed count exceeds every
remaining selected cutoff, making any later rejection logically impossible.
"""

import numpy as np
from scipy.special import gammaln

from jump import _bridge, _design, _integer, _masses


def _ordered(cut):
    if any(a > b for a, b in zip(cut, cut[1:])):
        raise ValueError("Expected nondecreasing rejection cutoffs")


def schedule(grid, cuts, target, mask):
    """Expand a preselected subset into a jump.evaluate policy."""
    grid = list(grid)
    if not _integer(target) or any(not _integer(n) for n in grid):
        raise ValueError("Expected integer target and prefixes")
    # The actual panel size is immaterial to decisions before full verification.
    lower_size = max(int(target), 1 + max(map(int, grid), default=0))
    n, cut, _, _ = _design(grid, cuts, [], target, lower_size)
    _ordered(cut)
    if not _integer(mask) or not 0 <= mask < (1 << len(grid)):
        raise ValueError("Invalid schedule mask")
    policy = [[0] * min(int(target), k + 1) for k in n]
    destination = 0
    last_cut = -1
    for i in range(len(grid), 0, -1):
        if cut[i] < 0 or not int(mask) & (1 << (i - 1)):
            continue
        policy[i] = [
            -1 if x <= cut[i] else destination if x <= last_cut else 0
            for x in range(len(policy[i]))
        ]
        destination = i
        last_cut = max(last_cut, cut[i])
    policy[0][0] = destination
    return policy


def scores(grid, cuts, counts, target, size=6000):
    """Return [failure images saved, net extra reads, missed hits] by bitmask.

    Totals are expectations over a uniform ordering at each fixed full count,
    including repeated counts. These are unnormalized sums, not sample means.
    """
    n, cut, labels, freq = _design(grid, cuts, counts, target, size)
    _ordered(cut)
    width = cut[-1] + 1
    if not width or not len(labels):
        return np.zeros((1 << (len(n) - 1), 3))

    logfact = gammaln(np.arange(n[-1] + 1) + 1.0)
    last = np.array([-1], dtype=int)
    values = None
    for i in range(len(n) - 1, 0, -1):
        # A suffix value omits its first read. The previous observed decision
        # pays for that read even if the next count exceeds all cutoffs. Counts
        # beyond the largest cutoff have no reward or later reads at any stage.
        x = np.arange(min(width, n[i] + 1))
        if values is None:
            skipped = np.zeros((len(x), 1, 3))
        else:
            bridge = _bridge(n[i], n[i + 1], len(x), len(values), logfact)
            skipped = (bridge @ values.reshape(len(values), -1)).reshape(len(x), -1, 3)
        # The new earliest bit is the least significant. Unselected looks only
        # project the future totals. No decision can use their unobserved count.
        values = np.repeat(skipped, 2, axis=1)
        if cut[i] >= 0:
            fail, hit = _masses(int(size), int(target), n[i], x, labels, freq)
            selected = values[:, 1::2, :]
            stop = x <= cut[i]
            selected[stop, :, 0] = (int(size) - n[i]) * fail[stop, None]
            selected[stop, :, 1] = -(fail + hit)[stop, None]  # displace final read
            selected[stop, :, 2] = hit[stop, None]
            proceed = (~stop[:, None]) & (x[:, None] <= last[None, :])
            selected[:, :, 1] += proceed * (fail + hit)[:, None]
            # No explicit zeroing beyond last is necessary. For x > last no
            # future rejection or second read is possible, and later y >= x.
        last = np.repeat(last, 2)
        last[1::2] = np.maximum(last[1::2], cut[i])

    result = values.sum(axis=0)
    result[last >= 0, 1] += freq.sum()
    return result
