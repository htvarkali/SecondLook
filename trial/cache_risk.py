"""Exact all-miss envelopes for independent cached validation permutations."""

from fractions import Fraction
from math import comb

BUDGET = Fraction(1, 100)


def occupancy_curve(counts, p=BUDGET):
    """Average p**occupied over subsets of each size for a fixed load vector.

    Entry q averages uniformly over the subsets of q distinct times.
    For a uniformly shuffled assignment, this is also the pointwise envelope
    for each *fixed* subset of that size, before the shuffle.
    """
    counts = tuple(counts)
    if not counts or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Expected nonnegative integer cache loads")
    if type(p) not in (int, Fraction) or not 0 <= p <= 1:
        raise ValueError("Use an integer or Fraction in [0,1]")
    a, d = p.numerator, p.denominator
    poly = [1]
    scale = 1
    for n in counts:
        if n == 0:
            continue
        # d * (1 - p + p*(1+x)**n) has constant d and integer coefficients.
        single = [d] + [a * comb(n, j) for j in range(1, n + 1)]
        expanded = [0] * (len(poly) + n)
        for i, value in enumerate(poly):
            for j, factor in enumerate(single):
                expanded[i + j] += value * factor
        poly = expanded
        scale *= d
    t = sum(counts)
    return tuple(Fraction(value, scale * comb(t, q)) for q, value in enumerate(poly))


def balanced_curve(times, slots, p=BUDGET):
    """Simultaneous minimax bounds at q=0..times, using balanced slot counts."""
    if type(times) is not int or times < 1 or type(slots) is not int or slots < 1:
        raise ValueError("Expected positive integer numbers of times and slots")
    base, extra = divmod(times, slots)
    return occupancy_curve([base + 1] * extra + [base] * (slots - extra), p)


if __name__ == "__main__":
    sizes = (1, 2, 4, 8, 16)
    curves = [balanced_curve(16, b) for b in sizes]
    print("q", *(f"B={b}" for b in sizes), sep=",")
    for q, values in enumerate(zip(*curves)):
        print(q, *values, sep=",")
