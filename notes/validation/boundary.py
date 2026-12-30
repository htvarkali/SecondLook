"""Find the smallest two-sided disclosure pinning the entire check-price interval."""

from fractions import Fraction
from itertools import combinations
from typing import NamedTuple

from certify import Problem, minimum


class Boundary(NamedTuple):
    price: Fraction | None  # Fraction, or None for unbounded
    misses: frozenset
    hits: frozenset
    rival: tuple | None  # tuple of times, or None for unbounded


def totals(p, schedule, negatives):
    """Updates, visits, solves and the observed late detections."""
    updates = visits = solves = 0
    late = set()
    for i, h in enumerate(p.hits):
        for j, t in enumerate(schedule, 1):
            if h is not None and t >= h and (i, t) not in negatives:
                solves += 1
                if t > h:
                    late.add((i, t))
                break
        updates += t
        visits += j
    return updates, visits, solves, frozenset(late)


def critical(p, negatives):
    """Enumerate schedules once. Minimize threshold, then number of late detections."""
    ub, vb, sb, _ = totals(p, p.support, negatives)
    best = None
    for size in range(len(p.grid) - 1):
        for interior in combinations(p.grid[1:-1], size):
            rival = (0, *interior, p.grid[-1])
            u, v, s, bits = totals(p, rival, negatives)
            slope = sb * v - vb * s
            if slope < 0:
                intercept = sb * u - ub * s
                assert intercept > 0
                key = (Fraction(intercept, -slope), len(bits), rival)
                if best is None or key < best[0]:
                    best = key, bits
    if best is None:
        return None, None, frozenset()
    (price, _, rival), bits = best
    return price, rival, bits


def pin(p, actual_negatives):
    """Exact minimum, with unit cost per signed post-hit cell. Exponential worst case."""
    actual = p.checked(actual_negatives)
    price, rival, bits = critical(p, actual)
    # Any finite crossover has integer numerator <= S_B n H, denominator >= 1.
    test = price if price is not None else Fraction(p.solves * len(p.hits) * p.grid[-1] + 1)
    at_test = Problem(p.grid, p.hits, test.denominator, test.numerator)
    misses, _, _ = minimum(at_test, actual)
    assert misses is not None
    return Boundary(price, misses, bits, rival)
