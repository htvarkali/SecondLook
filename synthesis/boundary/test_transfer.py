"""Exhaustive finite checks of the random-slot proof and transfer certificate."""

import unittest
from collections import Counter
from fractions import Fraction
from itertools import chain, combinations_with_replacement, product
from math import e, exp, log, prod, sqrt


def cdf(counts):
    """Two nontrivial cutoffs on the alphabet {0, 1, 2}."""
    return tuple(Fraction(sum(k <= t for k in counts), len(counts)) for t in (0, 1))


def deviation(left, right, *, upper=False):
    differences = [a - b for a, b in zip(left, right, strict=True)]
    return max(0, *differences) if upper else max(map(abs, differences))


def mean_value(distribution, score):
    p, q = distribution
    return p * score[0] + (q - p) * score[1] + (1 - q) * score[2]


def statistic(values, weight, source, upper):
    if not values:
        return Fraction(0)
    return weight * deviation(cdf(values), source, upper=upper) ** 2


class TestTransfer(unittest.TestCase):
    def test_slot_projection(self):
        # Four equiprobable starts. Length can reveal the counts.
        starts = ((), (0,), (1, 1), (2, 0))
        source = cdf(tuple(chain.from_iterable(starts)))
        self.assertEqual(source, (Fraction(2, 5), Fraction(4, 5)))
        slot_law = Counter()
        for sample in product(starts, repeat=3):
            pooled = tuple(chain.from_iterable(sample))
            mass = Fraction(len(pooled), 2)
            slots = [
                tuple(run[j] for run, j in zip(sample, draw, strict=True) if j < len(run))
                for draw in product(range(2), repeat=3)
            ]
            slot_law.update(slots)
            self.assertEqual(sum(map(len, slots)), len(slots) * mass)
            for upper in (True, False):
                observed = statistic(pooled, mass, source, upper)
                projected = [statistic(row, len(row), source, upper) for row in slots]
                for a in (0, Fraction(1, 8), Fraction(1, 2), 1):
                    self.assertLessEqual(
                        len(slots) * max(0, observed - a),
                        sum(max(0, x - a) for x in projected),
                    )

        # Given M, every ordered sequence has probability equal to its product law.
        for size in range(4):
            rows = {row: n for row, n in slot_law.items() if len(row) == size}
            total = sum(rows.values())
            self.assertEqual(len(rows), 3**size)
            for row, n in rows.items():
                self.assertEqual(Fraction(n, total), prod(Fraction((2, 2, 1)[k], 5) for k in row))
            if not size:
                continue
            for upper in (True, False):
                x = {row: statistic(row, size, source, upper) for row in rows}
                # The tail just before each atom checks the whole preceding interval.
                constant = 1 if upper else 2
                for a in sorted({0, *x.values()}):
                    tail = sum(n for row, n in rows.items() if x[row] >= a)
                    excess = sum(n * max(0, x[row] - a) for row, n in rows.items())
                    self.assertLessEqual(tail / total, constant * exp(-2 * a))
                    self.assertLessEqual(excess / total, constant * exp(-2 * a) / 2)

    def test_repetition_is_not_independence(self):
        # One fair start repeats its sole bit 100 times. The distance is always 1/2.
        def radius(b):
            return min(1, sqrt(log(2 * e / 0.05) / (2 * b)))

        for bit in (0, 1):
            counts = (bit,) * 100
            distance = deviation(cdf(counts), cdf((0, 1)))
            self.assertGreater(distance, radius(len(counts)))
            self.assertLessEqual(distance, radius(len(counts) / 100))

    def test_selection_with_shift_and_price_error(self):
        grid = tuple(combinations_with_replacement((0, 0.25, 0.5, 0.75, 1), 2))
        scores = ((0, 0, 0), (1, 0, -1), (-1, 1, 0), (0, -1, 1))
        outcomes = set()
        for empirical, source, target in product(grid, repeat=3):
            radius = deviation(empirical, source)
            shift = deviation(target, source)
            lower, truth, errors = [], [], []
            for score in scores:
                # Adverse price drift at every count, except for full evaluation.
                eta = 0.125 if any(score) else 0
                variation = sum(abs(a - b) for a, b in zip(score, score[1:]))
                error = min(1, radius + shift) * variation + eta
                estimate = mean_value(empirical, score)
                actual = mean_value(target, score) - eta
                self.assertLessEqual(abs(estimate - actual), error)
                if score[0] >= score[1] >= score[2]:
                    upper = deviation(empirical, source, upper=True)
                    self.assertLessEqual(estimate - actual, (upper + shift) * variation + eta)
                lower.append(estimate - error)
                truth.append(actual)
                errors.append(error)
            chosen = lower.index(max(lower))  # Full evaluation wins a tie at zero.
            outcomes.add(chosen)
            self.assertGreaterEqual(truth[chosen], 0)
            for value, error in zip(truth, errors, strict=True):
                self.assertGreaterEqual(truth[chosen], value - 2 * error)
        self.assertEqual(outcomes, set(range(len(scores))))

    def test_chunk_price_error(self):
        # Score a size-three panel in one to three chunks, or stop after a prefix.
        paths = ((3,), (1, 2), (2, 1), (1, 1, 1), (1,), (1, 1), (2,))
        widths = (0.125, 0.25, 0.5)
        for first, second in product(paths, repeat=2):
            coefficients = [
                int(h == 3) - (first.count(h) + second.count(h)) / 2 for h in range(1, 4)
            ]
            bound = sum(abs(c) * w for c, w in zip(coefficients, widths, strict=True))
            errors = []
            for drift in product(*[(-w, w) for w in widths]):
                cost = sum(drift[h - 1] for h in first + second) / 2
                errors.append(abs(drift[2] - cost))
            self.assertEqual(max(errors), bound)

    def test_nonuniform_order_can_break_count_transfer(self):
        # Same total, different chance of rejecting on a wrong first item.
        panels = ((0, 1, 0), (1, 0, 0))
        self.assertEqual(*map(sum, panels))
        self.assertNotEqual(*(bits[0] == 0 for bits in panels))
        self.assertEqual(*(bits.count(0) / len(bits) for bits in panels))


if __name__ == "__main__":
    unittest.main()
