"""Extra per-length safety constraints compatible with the frozen one-look code."""

from fractions import Fraction
from math import comb

from frontier import LEVEL, at, hull, points


def bounded(N, T, K, F, prices, cap, level=LEVEL):
    if not (0 <= K < T < N and 0 < level <= cap <= 1 and prices):
        raise ValueError("Invalid panel or risk limits")
    if not all(isinstance(a, (int, Fraction)) for a in (cap, level)):
        raise TypeError("Use exact rational budgets")
    A, B = comb(N, K), comb(N, T)
    stop = Fraction(cap) * B
    corners = [(0, 0)]
    for n, (r, c) in prices.items():
        if not 0 < n < N or any(type(z) != int or z < 0 for z in (F, r, c)):
            raise ValueError("Bad prices or prefix")
        chain = hull(points(N, T, K, n, F, r, c, A))
        corners.extend((x, y) for x, y in chain if x <= stop)
        if chain[-1][0] > stop:
            corners.append((stop, at(chain, stop)))
    return at(hull(corners), Fraction(level) * B) / A
