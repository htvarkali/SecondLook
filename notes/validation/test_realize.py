"""Exact rational trajectory checks, without enumerating schedules."""

import unittest
from fractions import Fraction
from itertools import product

if __package__:
    from .realize import Quadratic
    from .test_hardness import reduction
else:
    from realize import Quadratic
    from test_hardness import reduction


class TestRealization(unittest.TestCase):
    def check_trace(self, model, bits, *, direct=False):
        for rounded in (False, True):
            theta = model.initial(bits, rounded=rounded)
            self.assertEqual(len(theta), 8)
            self.assertLessEqual(sum(map(abs, theta)), 1)
            if rounded:
                scale = 6144 * (6 * (model.horizon + 1)) ** 7
                exact = model.initial(bits)
                self.assertEqual(
                    theta, tuple(Fraction(int(c * scale), scale) for c in exact)
                )
            margin = model.margin / (2 if rounded else 1)
            for bit, (num, den) in zip(bits, model.scores(theta), strict=True):
                self.assertGreater(den, 0)
                signed = num if bit else -num
                self.assertGreaterEqual(
                    signed * margin.denominator, den * margin.numerator
                )
                if direct:
                    self.assertEqual(Fraction(num, den), sum(theta) / 4)
                    theta = tuple(
                        x - model.step * alpha * x
                        for x, alpha in zip(theta, model.diagonal)
                    )

    def test_all_eight_bit_strings(self):
        model = Quadratic(7)
        self.assertEqual(model.step, Fraction(1, 8))
        self.assertEqual(model.margin, Fraction(1, 1536 * 48**7))
        self.assertEqual(min(model.diagonal), 1)
        self.assertLess(max(model.diagonal), 8)
        for bits in product((0, 1), repeat=8):
            with self.subTest(bits=bits):
                self.check_trace(model, bits, direct=True)

    def test_vertex_cover_completions(self):
        # Two edges, four vertices, budget one. The first pair shares a
        # vertex, the second is a matching. Both use the same quadratic.
        model = Quadratic(193)
        self.assertEqual(min(model.diagonal), 1)
        self.assertLess(max(model.diagonal), 8)
        for edges, cover in ((((0, 2), (0, 3)), True), (((0, 2), (1, 3)), False)):
            sets = tuple(
                sum(1 << i for i, edge in enumerate(edges) if v in edge)
                for v in range(4)
            )
            problem, misses = reduction(len(edges), sets, 1, full_grid=True)
            self.assertEqual(problem.grid[-1], model.horizon)
            self.assertEqual(problem.separate(misses).gap < 0, cover)
            # Every terminal filler has this same, fully determined trace.
            self.check_trace(model, (0,) * model.horizon + (1,))
            rows = 0
            for row, first in enumerate(problem.hits):
                if first == model.horizon:
                    continue
                rows += 1
                free = [t for t in problem.grid if t > first and (row, t) not in misses]
                self.assertEqual(len(free), 3)
                self.assertEqual(free[-1], model.horizon)
                for choices in product((0, 1), repeat=3):
                    bits = [0] * len(problem.grid)
                    bits[first] = 1
                    for t, choice in zip(free, choices):
                        bits[t] = choice
                    self.check_trace(model, bits)
            self.assertEqual(rows, 4)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Quadratic(0)
        model = Quadratic(8)
        for bits in ((0, 1), (2,) * 9, (0, 1) * 4 + (0,)):
            with self.assertRaises(ValueError):
                model.initial(bits)
        with self.assertRaises(ValueError):
            list(model.scores([Fraction(0)] * 7))


if __name__ == "__main__":
    unittest.main()
