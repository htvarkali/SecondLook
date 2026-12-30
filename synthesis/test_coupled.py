"""Verify the compact LP against explicit schedules and ordered samples."""

import unittest
from collections import defaultdict
from itertools import product
from math import prod

import numpy as np
from coupled import evaluate, solve
from scipy.optimize import linprog


def mask_residual(q, training, checks, m, alpha, ratio, policy, recovery):
    """Minimize cost minus ratio times hits. The optimum must be zero."""
    d = len(checks)
    cells = range(d + 1)
    masks = list(product((0, 1), repeat=d))  # 1 means check
    probabilities = defaultdict(float)
    for sample in product(cells, repeat=m):
        probabilities[tuple(sample.count(j) for j in cells)] += prod(q[j] for j in sample)
    n = len(probabilities) * len(masks)
    constraints = defaultdict(lambda: np.zeros(n))
    residual = np.zeros(n)
    for block, (counts, mass) in enumerate(probabilities.items()):
        for j, prob in enumerate(q):
            h = tuple(a + int(i == j) for i, a in enumerate(counts))
            for b, mask in enumerate(masks):
                col = block * len(masks) + b
                hit = j < d and mask[j]
                end = j if hit or not recovery else d
                bill = training[end] + sum(c for c, keep in zip(checks[: end + 1], mask) if keep)
                residual[col] += mass * prob * (bill - ratio * hit)
                if j < d and not hit:
                    constraints[h][col] = h[j]
    matrix = np.array(list(constraints.values()))
    limit = np.array([alpha * sum(h[:-1]) for h in constraints])
    # Check the candidate's risk on every augmented histogram, even off support.
    for h, bound in zip(constraints, limit, strict=True):
        risk = sum(
            h[j] * policy[tuple(a - int(i == j) for i, a in enumerate(h))][j]
            for j in range(d)
            if h[j]
        )
        if risk > bound + 1e-8:
            raise AssertionError((h, risk, bound))
    simplex = np.repeat(np.eye(len(probabilities)), len(masks), axis=1)
    lp = linprog(residual, matrix, limit, simplex, np.ones(len(probabilities)), method="highs")
    if not lp.success:
        raise AssertionError(lp.message)
    return lp.fun


class TestCoupled(unittest.TestCase):
    def check_case(self, q, training, checks, m, alpha):
        for recovery in (True, False):
            args = q, training, checks, m, alpha
            ratio, policy = solve(*args, recovery=recovery)
            value, miss = evaluate(q, training, checks, policy, recovery=recovery)
            self.assertAlmostEqual(value, ratio)
            self.assertLessEqual(miss, alpha + 1e-8)
            self.assertAlmostEqual(mask_residual(*args, ratio, policy, recovery), 0)

    def test_explicit_masks(self):
        rng = np.random.default_rng(42)
        for d, m, alpha in product(range(1, 5), range(3), (0, 0.1, 0.55)):
            q = rng.dirichlet(np.ones(d + 1))
            self.check_case(q, rng.random(d + 1).cumsum(), rng.random(d), m, alpha)
        self.check_case([0, 1, 0], [0, 1, 1], [2, 1], 2, 0.2)

    def test_examples(self):
        for k in (0.25, 0.5, 1.0):
            args = [0.1, 0.15, 0.5, 0.25], np.arange(1, 5) * k, [1] * 3
            self.check_case(*args, 3, 0.2)
            ratio, p = solve(*args, 3, 0.2)
            optimistic, other = solve(*args, 3, 0.2, recovery=False)
            if k == 0.25:
                self.assertGreater(evaluate(*args, p, independent=True)[0], ratio)
            else:
                self.assertGreater(evaluate(*args, other)[0], ratio)
            if k == 1:
                self.assertLess(optimistic, 7.4)
                self.assertAlmostEqual(ratio, 7.4)
                self.assertAlmostEqual(evaluate(*args, p)[1], 0)

    def test_invalid(self):
        for q, training, checks, m, alpha in (
            ([0, 1], [1, 2], [1], 2, 0.1),
            ([0.1, 0.9], [2, 1], [1], 2, 0.1),
            ([0.1, 0.9], [1, 2], [1], 2, 1),
        ):
            with self.assertRaises(ValueError):
                solve(q, training, checks, m, alpha)
