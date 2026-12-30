"""Exact integer hulls for a one-look screen. See THEORY.md."""

from fractions import Fraction
from functools import lru_cache
from math import comb

LEVEL = Fraction(1, 100)


@lru_cache(maxsize=48)
def partials(N, k, n):
    # Entries start at the lower support bound. Each has denominator binom(N,k).
    lo = max(0, k + n - N)
    atom = comb(n, lo) * comb(N - n, k - lo)
    cdf = [atom]
    for x in range(lo, min(k, n)):
        atom = atom * (n - x) * (k - x) // ((x + 1) * (N - n - k + x + 1))
        cdf.append(cdf[-1] + atom)
    if cdf[-1] != comb(N, k):
        raise ArithmeticError("Unnormalized CDF")
    return lo, cdf


def points(N, T, K, n, F, R, C, A):
    # Common integer coordinates (binom(N,T)*risk, binom(N,K)*gain).
    base = (F - C) * A
    yield 0, base
    if R >= C:
        return
    start, fail = partials(N, K, n)
    offset, null = partials(N, T, n)
    for x, y in enumerate(fail, start):
        yield (0 if x < offset else null[x - offset]), base + (C - R) * y


def hull(vertices):
    chain = []
    for x, y in sorted(vertices, key=lambda p: (p[0], -p[1])):
        if chain and (x == chain[-1][0] or y <= chain[-1][1]):
            continue
        while len(chain) > 1:
            a, b = chain[-2]
            c, d = chain[-1]
            if (d - b) * (x - c) > (y - d) * (c - a):
                break
            chain.pop()
        chain.append((x, y))
    return chain


def at(chain, budget):
    a, b = chain[0]
    if a != 0:
        raise ValueError("No zero-risk action")
    for x, y in chain[1:]:
        if x > budget:
            return b + (budget - a) * (y - b) / (x - a)
        a, b = x, y
    return Fraction(b)


def solve(N, T, K, F, prices, level=LEVEL):
    """Best separate and mixed gains in the input integer time units."""
    if not (0 <= K < T < N and 0 < level < 1 and isinstance(level, Fraction) and prices):
        raise ValueError("Expected a failing count and a rational level")
    A = comb(N, K)
    budget = level * comb(N, T)
    joint = [(0, 0)]
    separate = Fraction(0)
    for n, (R, C) in prices.items():
        if not 0 < n < N or any(type(z) != int or z < 0 for z in (R, C, F)):
            raise ValueError("Bad prices or prefix")
        chain = hull(points(N, T, K, n, F, R, C, A))
        separate = max(separate, at(chain, budget))
        joint.extend(chain)
    return separate / A, at(hull(joint), budget) / A


def ceiling(N, T, counts, full, prices, residual, rep):
    """Input prices are sums over rep timing blocks. Residual is unscaled."""
    from collections import Counter

    if rep <= 0 or residual < 0 or any(k < 0 or k > N for k in counts):
        raise ValueError("Invalid residual or count")
    S = sum(k >= T for k in counts)
    W = residual + Fraction(full * len(counts), rep)
    if not S or W <= 0:
        raise ValueError("Need at least one verified hit and positive clock")
    G = H = Fraction(0)
    D = max(0, max(c - full for _, c in prices.values()))
    for k, mult in Counter(k for k in counts if k < T).items():
        g, h = solve(N, T, k, full, prices)
        if not 0 <= g <= h <= (2 - LEVEL) * g + (1 - LEVEL) * D:
            raise ArithmeticError("Gain bound violated")
        G += g * mult / rep
        H += h * mult / rep
    m = min(full, min(c for _, c in prices.values()))
    r = min(a for a, _ in prices.values())
    credit = Fraction(S * (full - m), rep)
    B = W - Fraction(S * full, rep) - H
    if B < 0:
        raise ArithmeticError("Negative baseline")
    return dict(
        separate=100 * (G + credit) / W,
        shared=100 * (H + credit) / W,
        raw=100 * (H + credit + LEVEL * S * max(0, m - r) / rep) / W,
        B=B,
        U=residual,
        S=S,
        L=len(counts),
        W=W,
    )
