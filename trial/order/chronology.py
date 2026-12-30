"""Exact certificates for particular chronological cache-allocation games.

A strategy is chosen before the qualifying times are known. The adversary
chooses their time labels without seeing the realized assignment. Each
cache slot is an independent permutation, fixed across its assigned times.
"""

from fractions import Fraction
from math import comb

DEFAULT = Fraction(1, 100)


def _parameters(times, slots, p):
    if type(times) is not int or type(slots) is not int or times < 3 or slots < 1:
        raise ValueError("Require integer times >= 3 and positive integer slots")
    if type(p) is not Fraction or not 0 < p < 1:
        raise ValueError("Use an exact Fraction strictly between zero and one")


def triple_value(times, slots, p=DEFAULT):
    """Minimax number of initial missed opportunities when exactly three qualify.

    The formula is certified only in the stated regimes. A cache with one
    slot, or enough slots for all times, has a trivial optimal assignment.
    """
    _parameters(times, slots, p)
    if slots == 1:
        return 3 * p
    baseline = p + p**2 + p**3
    if slots >= times:
        return baseline
    if slots == 2:
        if times == 3:
            return p + 2 * p**2
        rho = Fraction(times % 2 - times, times * (times - 1))
        return 3 * p**2 + p * (1 - p) * (7 + 5 * rho) / 4
    if times <= 2 * slots and p * (times - 3) <= 1:
        n = times - 1
        pair = Fraction(n - slots, comb(n, 2))
        return baseline + p * (1 - p) * ((1 + p) * pair + 2 * p / n)
    raise ValueError("Outside the proved three-opportunity regimes")


def single_repeat_value(times, weights, p=DEFAULT):
    """Weighted minimax loss for B=T-1 with q qualifying visits.

    weights[j-1] charges missing all of the first j qualifying visits.
    """
    _parameters(times, times - 1, p)
    weights = tuple(weights)
    q = len(weights)
    if not 3 <= q <= times or any(type(w) not in (int, Fraction) or w < 0 for w in weights):
        raise ValueError("Require 3..T nonnegative exact prefix weights")
    if (q - 2) * weights[-2] < (times - q) * p * weights[-1]:
        raise ValueError("Outside the sufficient weight condition")
    base = sum(w * p**j for j, w in enumerate(weights, 1))
    penalty = (1 - p) * p ** (q - 1) * weights[-1] * Fraction(q - 1, times - 1)
    return base + penalty


def balanced_triple(times, slots, p=DEFAULT):
    """Reference for a uniformly shuffled balanced load vector."""
    _parameters(times, slots, p)
    size, extra = divmod(times, slots)

    def same(j):
        sets = extra * comb(size + 1, j) + (slots - extra) * comb(size, j)
        return Fraction(sets, comb(times, j))

    baseline = p + p**2 + p**3
    excess = (1 + 3 * p) * same(2) + (1 - 2 * p) * same(3)
    return baseline + p * (1 - p) * excess


if __name__ == "__main__":
    print("T,B,q,p,uniform_balanced,chronological_minimax")
    for t, b in ((4, 3), (5, 2), (8, 5), (16, 2), (16, 8), (16, 12), (16, 15)):
        print(t, b, 3, DEFAULT, balanced_triple(t, b), triple_value(t, b), sep=",")
