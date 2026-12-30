"""Exact finite-bank voting moments. The first category is always the gold one."""
from collections import defaultdict
from functools import lru_cache
from math import comb, fsum
from typing import NamedTuple


class Moments(NamedTuple):
    mean: float
    second: float

    @property
    def variance(self):
        return max(0., self.second - self.mean**2)


@lru_cache(maxsize=100_000)
def vote_moments(gold, wrong, k):
    """Mean and second moment of tie credit on a uniform physical k-subset.

    Count recurrence from Gui, Chen & Shen (2026), equations 5 and 6.
    The second moment uses squared fractional tie credit.
    """
    n = gold + sum(wrong)
    if not 1 <= k <= n:
        raise ValueError("Requested subset is empty or exceeds the observed bank")
    largest = max(wrong, default=0)
    if gold == 0 or gold + (n - k) < largest:
        return Moments(0., 0.)
    if gold - (n - k) > largest:
        return Moments(1., 1.)
    total = comb(n, k)
    mean, second = [], []
    for c in range(max(1, gold - (n - k)), min(gold, k) + 1):
        if c > largest:
            mass = comb(gold, c) * comb(n - gold, k - c) / total
            mean.append(mass)
            second.append(mass)
            continue
        ways = {(k - c, 0): comb(gold, c)}
        remaining = n - gold
        for h in wrong:
            remaining -= h
            new = defaultdict(int)
            for (needed, ties), weight in ways.items():
                for x in range(max(0, needed - remaining), min(h, c, needed) + 1):
                    new[needed - x, ties + (x == c)] += weight * comb(h, x)
            ways = new
            if not ways:
                break
        for (needed, ties), weight in ways.items():
            if not needed:
                mean.append(weight / (total * (1 + ties)))
                second.append(weight / (total * (1 + ties)**2))
    return Moments(fsum(mean), fsum(second))


def subset_moments(gold, wrong, sizes, k):
    """Moments of U(prefix,k) over random prefixes for several prefix sizes.

    Collapse permutations of wrong categories only after charging all their
    physical multiplicities. For each state the prefix size fixes gold count.
    """
    n = gold + sum(wrong)
    if not 1 <= k <= min(sizes) <= max(sizes) <= n:
        raise ValueError("Need k <= observed prefix size <= complete bank size")
    expected = vote_moments(gold, wrong, k).mean
    if gold == 0 or gold + (n-k) < max(wrong, default=0) or gold - (n-k) > max(wrong, default=0):
        return {size: Moments(expected, expected**2) for size in sizes}
    states = {(): 1}
    remaining = n
    for h in wrong:
        remaining -= h
        new = defaultdict(int)
        for counts, ways in states.items():
            used = sum(counts)
            for take in range(max(0, min(sizes)-remaining-used), min(h, max(sizes)-used)+1):
                key = tuple(sorted(counts + (take,), reverse=True)) if take else counts
                new[key] += ways * comb(h, take)
        states = new
    moments = {}
    for size in sizes:
        total = comb(n, size)
        weights, scores, squares = 0, [], []
        for counts, ways in states.items():
            c = size - sum(counts)
            if 0 <= c <= gold:
                weight = ways * comb(gold, c)
                largest = counts[0] if counts else 0
                if c == 0 or c + size - k < largest:
                    score = 0.
                elif c - (size - k) > largest:
                    score = 1.
                else:
                    score = vote_moments(c, counts, k).mean
                weights += weight
                scores.append(weight * score)
                squares.append(weight * score**2)
        if weights != total or abs(fsum(scores)/total - expected) > 1e-12:
            raise ArithmeticError("Nested sampling failed the uniform-subset identity")
        moments[size] = Moments(expected, fsum(squares)/total)
    return moments
