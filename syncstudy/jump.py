"""Optimize which intermediate checks to buy on a fixed, already certified grid.

The policy has a row for zero observations and then one row per grid point.
Column x means x correct so far. Actions are -1 for rejection, 0 for full
verification, or a later one-based grid index to inspect. Unstored states
x >= target always go straight to full verification.
"""

from math import isfinite
from numbers import Integral, Real

import numpy as np
from scipy.special import gammaln
from scipy.stats import hypergeom


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _design(grid, cuts, counts, target, size):
    grid, cuts, counts = list(grid), list(cuts), list(counts)
    if not all(_integer(x) for x in (size, target, *grid, *cuts, *counts)):
        raise ValueError("Integer counts, prefixes and thresholds required")
    if not 0 < target <= size or len(grid) != len(cuts):
        raise ValueError("Invalid target or number of cutoffs")
    n = [0, *map(int, grid)]
    if any(a >= b for a, b in zip(n, n[1:] + [size])):
        raise ValueError("Prefixes must increase strictly between zero and panel size")
    if any(not -1 <= c <= min(k, target - 1) for k, c in zip(grid, cuts)):
        raise ValueError("Invalid rejection threshold")
    if any(k < 0 or k > size for k in counts):
        raise ValueError("Full count outside panel")
    labels, freq = np.unique(np.asarray(counts, dtype=int), return_counts=True)
    return n, [-1, *map(int, cuts)], labels, freq


def _bridge(n, m, width, next_width, logfact):
    """Conditional law of the earlier prefix count given the later count.

    At count y all strings of length m are equally likely under every full K.
    Normalizing binom(n,x) binom(m-n,y-x) over x gives the bridge columns.
    No omitted x can precede a retained y because x <= y < target.
    """
    if n == 0:
        return np.ones((1, next_width))
    x = np.arange(width)[:, None]
    gap = np.arange(next_width)[None, :] - x
    valid = (gap >= 0) & (gap <= m - n)
    gap = gap.clip(0, m - n)
    logw = -logfact[x] - logfact[n - x] - logfact[gap] - logfact[m - n - gap]
    logw[~valid] = -np.inf
    weights = np.exp(logw - logw.max(axis=0))
    return weights / weights.sum(axis=0)


def _masses(size, target, n, x, labels, freq):
    # Compute from the full counts at every look. A rejected-state truncation
    # at the next look would incorrectly omit paths that cross target later.
    mass = np.zeros((len(x), 2))
    for j in range(0, len(labels), 128):
        k = labels[j : j + 128]
        hits = k >= target
        weights = np.column_stack((~hits, hits)) * freq[j : j + 128, None]
        mass += hypergeom.pmf(x[:, None], size, k[None, :], n) @ weights
    return mass[:, 0], mass[:, 1]


def _backward(grid, cuts, counts, target, size, *, prices=None, policy=None):
    n, cut, labels, freq = _design(grid, cuts, counts, target, size)
    target, size = int(target), int(size)
    if prices is None and (policy is None or len(policy) != len(n)):
        raise ValueError("Missing policy rows")
    actions = [None] * len(n)
    logfact = gammaln(np.arange(n[-1] + 1) + 1.0)
    future = None
    for i in reversed(range(len(n))):
        x = np.arange(min(target, n[i] + 1))
        fail, hit = _masses(size, target, n[i], x, labels, freq)
        mass = fail + hit
        # Unnormalized expected totals, indexed by observed count, action and
        # component (failure images avoided, net extra reads, missed hits).
        # The first two actions reject or proceed directly to full verification.
        options = np.zeros((len(x), 2 + len(n) - i - 1, 3))
        options[:, 0, 0] = (size - n[i]) * fail
        # An early rejection replaces the full-panel read. Its incoming
        # read was already booked by the previous stage (or the initial choice).
        options[:, 0, 1] = -mass
        options[:, 0, 2] = hit
        if future is not None:
            # Project every later value through one consecutive bridge. Given
            # an intermediate count, past observations cannot inform the
            # remaining bits. Composing these bridges therefore permits any
            # jump without materializing all pairs of transition matrices.
            bridge = _bridge(n[i], n[i + 1], len(x), len(future), logfact)
            projected = (bridge @ future.reshape(len(future), -1)).reshape(len(x), -1, 3)
            options[:, 2:] = projected
            # Charge reaching the destination, including paths whose count
            # there is >= target and thus have zero future value.
            options[:, 2:, 1] += mass[:, None]
        if prices is not None:
            fee, penalty = prices
            score = options[:, :, 0] - fee * options[:, :, 1] - penalty * options[:, :, 2]
            score[x > cut[i], 0] = -np.inf
            # Last maximum wins in order (-1, 0, i+1, ..., last).
            col = score.shape[1] - 1 - np.argmax(score[:, ::-1], axis=1)
            col[mass == 0] = 1
            actions[i] = np.where(col < 2, col - 1, col + i - 1).tolist()
        else:
            row = policy[i]
            if len(row) != len(x) or any(
                not _integer(a) or not (a == 0 or (a == -1 and k <= cut[i]) or i < a < len(n))
                for k, a in enumerate(row)
            ):
                raise ValueError("Invalid jump, rejection or policy shape")
            a = np.asarray(row, dtype=int)
            col = np.where(a <= 0, a + 1, a - i + 1)
        best = options[x, col]
        if i:
            # Store each V_j at this layer without any fees for skipped looks.
            # Reading at j is charged exactly once, by the action that jumps there.
            future = (
                best[:, None, :]
                if future is None
                else np.concatenate((best[:, None, :], projected), axis=1)
            )
    return actions, dict(zip(("saved", "reads", "misses"), best[0].tolist()))


def fit(grid, cuts, counts, target, fee, penalty, size=6000):
    """Maximize saved images minus fee per extra read and penalty per missed hit.

    Since every rejection is also a rejection on the complete grid with the
    same ordered bits, a certified full-grid error bound survives any jumps.
    This routine does not certify the supplied full-grid thresholds.
    """
    if not all(
        isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) and x >= 0
        for x in (fee, penalty)
    ):
        raise ValueError("Expected finite nonnegative prices")
    if penalty < fee:
        raise ValueError("Miss penalty must cover the displaced final read")
    return _backward(grid, cuts, counts, target, size, prices=(float(fee), float(penalty)))[0]


def evaluate(grid, cuts, policy, counts, target, size=6000):
    """Evaluate fixed choices under uniform orders on the supplied count multiset.

    Evaluate each checkpoint separately through full verification or rejection.
    Reads count all scoring transfers minus one per checkpoint. No image
    credit for skipping hits and no recovery costs after a missed first hit.
    """
    if policy is None:
        raise ValueError("Policy required")
    return _backward(grid, cuts, counts, target, size, policy=policy)[1]
