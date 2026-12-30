"""Exact minimax certificates for three qualifying visits, T <= 2B and p(T-3) > 1."""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import ceil, comb


def _parameters(t, b, p):
    if type(t) is not int or type(b) is not int or not 5 <= t <= 2 * b or t <= b:
        raise ValueError("Expected 5 <= T <= 2B and B < T")
    if type(p) is not Fraction or not 0 < p < 1 or p * (t - 3) <= 1:
        raise ValueError("Use an exact Fraction in (0,1) with p(T-3)>1")
    return t - 2, t - b, 1 + 1 / p


def critical_mix(t, b, p):
    """None for a uniform matching, else a law on the number of cross pairs.

    Exclude the pair of final labels and sample uniformly among matchings
    with the specified number of pairs joining an early and a final label.
    """
    n, size, lam = _parameters(t, b, p)
    if lam <= n - 1 or 2 * size == t:
        return None
    d = (n + 3) * lam - n + 1
    mean = 4 * size * lam / d
    low = int(mean)
    if mean == low:
        return {low: Fraction(1)}
    return {low: low + 1 - mean, low + 1: mean - low}


def value(t, b, p):
    """Minimax expected number of qualifying visits missed before stopping."""
    n, size, lam = _parameters(t, b, p)
    if critical_mix(t, b, p) is None:
        risk = size * (lam + 2) / comb(t, 2)
    else:
        d = (n + 3) * lam - n + 1
        risk = 2 * lam * (lam + 1) * size / (n * d)
    return p + p**2 + p**3 + p**2 * (1 - p) * risk


def _last_two(n, a, b, c):
    """Triple law with masses on XXY, XXZ and XYZ, X the first n labels."""
    result = {}
    for i, j in combinations(range(n), 2):
        result[i, j, n] = a / comb(n, 2)
        result[i, j, n + 1] = b / comb(n, 2)
    for i in range(n):
        result[i, n, n + 1] = c / n
    return result


def edge_prices(triples, lam):
    result = Counter()
    for (i, j, k), prob in triples.items():
        result[i, j] += lam * prob
        result[i, k] += prob
        result[j, k] += prob
    return result


def regular_block(lam):
    """A regular edge-price certificate on ceil(lam+2)+1 time labels."""
    h = lam + 2
    m = ceil(h)
    alpha = h / m
    c = 2 * (2 * alpha - 1) / (lam + 1)
    beta = 1 - h / (m + 1)
    w = 2 * alpha / (m + 1)
    core = _last_two(m - 2, 1 - alpha, alpha - c, c)
    result = {q: beta * mass for q, mass in core.items()}
    for (i, j), price in edge_prices(core, lam).items():
        result[i, j, m] = (w - beta * price) / lam
    return result


def dual(t, b, p):
    """Explicit lower-bound law on triples for small certificate checks.

    The value formula above avoids enumerating subsets. This routine expands
    uniform block embeddings for inspection only.
    """
    n, size, lam = _parameters(t, b, p)
    if lam <= n - 1:
        block = regular_block(lam)
        length = ceil(lam + 2) + 1
        result = Counter()
        count = comb(t, length)
        for labels in combinations(range(t), length):
            for (i, j, k), weight in block.items():
                result[labels[i], labels[j], labels[k]] += weight / count
        return dict(result)
    if 2 * size == t:
        return _last_two(
            n, (n - lam) / (2 * (n + 1)), (n - 2 + lam) / (2 * (n + 1)), Fraction(2, n + 1)
        )
    d = (n + 3) * lam - n + 1
    return _last_two(n, lam * (n - lam) / d, (lam**2 - lam + n - 1) / d, 2 * (2 * lam - n + 1) / d)


if __name__ == "__main__":
    print("T,B,p,uniform,optimal,cross_pair_law")
    for t, b, p in [
        (5, 3, Fraction(2, 3)),
        (6, 3, Fraction(2, 5)),
        (6, 4, Fraction(2, 5)),
        (7, 4, Fraction(2, 7)),
        (8, 5, Fraction(3, 5)),
        (16, 12, Fraction(2, 25)),
    ]:
        base = p + p * p + p**3
        standard = base + p**2 * (1 - p) * (t - b) * (3 + 1 / p) / comb(t, 2)
        law = critical_mix(t, b, p)
        txt = "uniform" if law is None else " ".join(f"{h}={mass}" for h, mass in law.items())
        print(t, b, p, standard, value(t, b, p), txt, sep=",")
