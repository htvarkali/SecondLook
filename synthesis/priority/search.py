"""Exact hypergeometric boundaries and paired development-only policy search."""

from itertools import combinations
from math import isfinite
from operator import index

import numpy as np

N = 12_288
STEP = 1_024
CENSUSES = (0, 256, 512, 1024, 1536, 2048, 3072, 4096)
REPS = 32


def cutoffs(M, n, max_errors, permille):
    """Smallest x with Pr[Hypergeom(M, min(K,M), n) >= x] <= permille/1000.

    Entry K is the threshold for K remaining errors. A threshold of n+1
    means the rejection is impossible. Counts are exact Python integers.
    """
    M, n, max_errors, permille = map(index, (M, n, max_errors, permille))
    if not (0 <= n <= M and max_errors >= 0 and 0 <= permille <= 1000):
        raise ValueError("Invalid population, draw count, error bound or risk")
    if permille == 1000:
        return (0,) * (max_errors + 1)
    # For k errors, D = C(M,k), h = number of placements with X >= x,
    # b = number with X = x-1. Adding one uniformly chosen error can
    # increase X by at most one. Only the boundary mass can newly cross.
    x, D, h, b = 1, 1, 0, 1
    result = [x]
    for k in range(min(max_errors, M)):
        D = D * (M - k) // (k + 1)
        h = (h * (M - k) + b * (n - x + 1)) // (k + 1)
        if 1000 * h > permille * D:
            b = b * (n - x + 1) // x
            h -= b
            x += 1
        else:
            b = b * (M - n - k + x - 1) // (k + 2 - x)
        result.append(x)
    return tuple(result + [n + 1] * max(0, max_errors - M))


def _allocations(count):
    """All positive integer compositions of the 10 per mille budget."""
    for splits in combinations(range(1, 10), count - 1):
        yield tuple(y - x for x, y in zip((0, *splits), (*splits, 10)))


def _pack(mask):
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


def _complement_counts(panel, permutations, ranks, census, grid):
    """Same random orders, filtered stably to each complement. No path sampling."""
    counts = np.empty((len(grid), len(permutations), panel.shape[1]), dtype=np.int32)
    for rep, permutation in enumerate(permutations):
        ids = permutation[ranks[permutation] >= census]
        rows = panel[ids[:grid[-1] - census]]
        left = 0
        for j, length in enumerate(grid):
            right = length - census
            counts[j, rep] = rows[left:right].sum(axis=0, dtype=np.int32)
            left = right
    np.cumsum(counts, axis=0, out=counts)
    return counts


def _masks(panel, permutations, order, ranks, errors, grid, census):
    # Each bit stands for one permutation and one retained development check.
    # A false rejection on a passing check always buys the complete suffix.
    c = panel[order[:census]].sum(axis=0, dtype=np.int32)
    passing = panel.sum(axis=0, dtype=np.int32) <= errors
    k = np.clip(errors - c, 0, N - census)
    M = N - census
    counts = _complement_counts(panel, permutations, ranks, census, grid)
    masks = {}
    for length, x in zip(grid, counts):
        n = length - census
        abandon = _pack(x * M <= k * n)
        for spend in range(1, 11):
            table = np.asarray(cutoffs(M, n, int(k.max()), spend), dtype=np.int32)
            rejected = (c > errors) | (x >= table[k])
            reject = _pack(rejected & ~passing)
            forced = _pack(rejected & passing)
            masks[length, spend] = (reject, forced, abandon)
    return masks


def _score(lengths, spends, abandon, masks, prices, scenarios):
    """Price split forwards, reusing every earlier prediction on completion."""
    active = (1 << scenarios) - 1
    cost, images, left = 0, N * scenarios, 0
    for length, spend in zip(lengths, spends):
        reject, forced, give_up = masks[length, spend]
        arriving = active.bit_count()
        cost += arriving * prices[length - left]
        rejected = (active & reject).bit_count()
        images -= rejected * (N - length)
        if length == lengths[-1]:
            active = 0
        else:
            active &= ~(reject | forced | (give_up if abandon else 0))
        completed = arriving - rejected - active.bit_count()
        cost += completed * prices[N - length]
        left = length
    return cost, images


def fit(bits, order, target, prices, seed):
    """Optimize four nested policy families for the given panel and price table.

    bits has shape (retained checks, N), with True for an error. The highest
    priority IDs appear first in order. Prices map each chunk size to ns.
    Returned predictions are averages over checks and paired permutations.
    """
    bits, order = np.asarray(bits), np.asarray(order)
    target = index(target)
    if bits.ndim != 2 or bits.shape[1] != N or not len(bits) or bits.dtype.kind != "b":
        raise ValueError("Expected a nonempty Boolean matrix of error indicators")
    if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(N)):
        raise ValueError("Expected a permutation of all panel IDs")
    if not 0 <= target <= N:
        raise ValueError("Target must lie in the panel")
    chunks = range(STEP, N + 1, STEP)
    if any(n not in prices or not isfinite(prices[n]) or prices[n] <= 0 for n in chunks):
        raise ValueError("Expected a finite, positive price for each chunk size")
    prices = {n: float(prices[n]) for n in chunks}
    rng = np.random.Generator(np.random.PCG64(seed))
    permutations = [rng.permutation(N) for _ in range(REPS)]
    panel = np.ascontiguousarray(bits.T)
    ranks = np.empty(N, dtype=np.int32)
    ranks[order] = np.arange(N)
    scenarios = REPS * len(bits)
    best = {}
    for census in CENSUSES:
        grid = [n for n in range(STEP, N, STEP) if n > census]
        masks = _masks(panel, permutations, order, ranks, N - target, grid, census)
        for count in (1, 2, 3):
            families = ["priority_multi"]
            if not census:
                families.append("multi")
            if count == 1:
                families.append("priority_one")
                if not census:
                    families.append("one")
            for lengths in combinations(grid, count):
                for spends in _allocations(count):
                    for abandon in ((False,) if count == 1 else (False, True)):
                        cost, images = _score(lengths, spends, abandon, masks, prices, scenarios)
                        key = (cost, count, census, lengths, spends, abandon)
                        for family in families:
                            if family not in best or key < best[family][0]:
                                best[family] = key, images
    result = {}
    for family, ((cost, _, census, lengths, spends, abandon), images) in best.items():
        result[family] = {
            "census": census, "lengths": list(lengths), "spends": list(spends),
            "abandon": abandon, "predicted_ns": cost / scenarios,
            "predicted_images": images / scenarios,
        }
    return result
