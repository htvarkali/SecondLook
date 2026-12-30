"""Independent tiny-panel checks of the constrained validation certificate.

Only the tested module uses a numerical oracle. These references enumerate
binary strings and deterministic policies with Python integers and fractions.
"""

import unittest
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb

import frontier


def all_history_points(size, target, grid, counts, fee, penalty, capped):
    """Enumerate decision trees, allowing different actions on 01 and 10.

    Each return value is (score, number of rejected strings with K=T).
    The recursion does not merge histories, truncate at T, or compute a bridge.
    """
    freq = Counter(counts)
    universe = list(product((0, 1), repeat=size))

    def policies(prefix):
        n = len(prefix)
        possible = [s for s in universe if s[:n] == prefix]
        below = above = Fraction(0)
        null = 0
        for s in possible:
            k = sum(s)
            mass = Fraction(freq[k], len(counts) * comb(size, k))
            if k < target:
                below += mass
            else:
                above += mass
            null += int(k == target)
        yield Fraction(0), 0
        if n and (not capped or (size + 1) * sum(prefix) <= n * (target + 1)):
            yield (size - n + fee) * below + (fee - penalty) * above, null
        for m in grid:
            if m <= n:
                continue
            branches = [list(policies(prefix + x)) for x in product((0, 1), repeat=m - n)]
            for choices in product(*branches):
                score, missed = zip(*choices)
                yield sum(score) - fee * (below + above), sum(missed)

    return [(gain, Fraction(hits, comb(size, target))) for gain, hits in policies(())]


def evaluate_by_strings(size, target, grid, counts, fee, penalty, policy):
    """Run the policy on every possible ordering. Charge observed reads directly."""
    reward = [0] * (size + 1)
    rejects = [0] * (size + 1)
    for bits in product((0, 1), repeat=size):
        k = sum(bits)
        reads = x = n = stage = 0
        while True:
            action = policy[stage][x] if x < target else 0
            if action == 0:
                reads += 1  # Full verification.
                break
            if action == -1:
                rejects[k] += 1
                reward[k] += size - n if k < target else -penalty
                break
            if not stage < action <= len(grid):
                raise AssertionError("Invalid jump")
            stage = action
            reads += 1
            n = grid[stage - 1]
            x = sum(bits[:n])
        reward[k] -= (reads - 1) * fee
    score = sum(Fraction(reward[k], comb(size, k)) for k in counts) / len(counts)
    risks = [Fraction(rejects[k], comb(size, k)) for k in range(target, size + 1)]
    return score, risks


class FrontierTest(unittest.TestCase):
    def test_dual_equals_exhaustive_tree_search(self):
        budget = Fraction(1, 17)
        for counts, fee, penalty in [([0, 1, 1, 4], 1, 6), ([0, 1, 2, 4], 0, 1)]:
            args = (4, 2, [1, 2, 3], counts, fee, penalty)
            weights = frontier.masses(*args[:4])
            for capped in (False, True):
                trees = all_history_points(*args, capped)
                if not capped:
                    self.assertEqual(len(trees), 4469)
                best = {}
                for gain, risk in trees:
                    best[risk] = max(best.get(risk, gain), gain)
                for price in map(Fraction, (0, "2/7", "7/3", "41/5", 1024)):
                    expected = max(gain + price * (budget - risk) for risk, gain in best.items())
                    actual = frontier.exact_upper(*args, weights, price, budget, restricted=capped)
                    self.assertEqual(actual, expected)

    def test_all_capped_count_policies(self):
        args = (5, 2, [1, 3, 4], [0, 1, 1, 3, 5], 1, 4)
        weights = frontier.masses(*args[:4])
        # Legal actions at x=0 and 1. The first look has cap 0, the others 1.
        menus = [
            [(0,), (1,), (2,), (3,)],
            list(product((-1, 0, 2, 3), (0, 2, 3))),
            list(product((-1, 0, 3), repeat=2)),
            list(product((-1, 0), repeat=2)),
        ]
        for policy in product(*menus):
            score, risks = evaluate_by_strings(*args, policy)
            self.assertEqual(frontier.objective(*args, weights, policy), (score, risks[0]))
            self.assertEqual(risks, sorted(risks, reverse=True))

    def test_mixture_certificate_and_rounded_ticks(self):
        for counts, fee, penalty in [([0, 0, 1, 2, 4], 1, 1), ([0, 1, 1, 4], 1, 6)]:
            args = (4, 2, [1, 2, 3], counts, fee, penalty)
            budget = Fraction(1, 100)
            result = frontier.certify(*args, limit=budget)
            low, lo = evaluate_by_strings(*args, result["safe"])
            high, hi = evaluate_by_strings(*args, result["other"])
            rate = Fraction(result["other_ticks"], result["ticks"])
            self.assertLess(lo[0], budget)
            self.assertGreater(hi[0], budget)
            fraction = (budget - lo[0]) / (hi[0] - lo[0])
            self.assertTrue(rate <= fraction < rate + Fraction(1, result["ticks"]))
            score = low + rate * (high - low)
            risks = [a + rate * (b - a) for a, b in zip(lo, hi, strict=True)]
            self.assertEqual(score, result["lower"])
            self.assertEqual(risks[0], result["risk"])
            self.assertLessEqual(max(risks), budget)
            self.assertLessEqual(score, result["upper"])

    def test_invalid_policy_rejected_even_for_unreached_states(self):
        args = (5, 2, [1, 3], [0, 1, 5], 1, 3)
        weights = frontier.masses(*args[:4])
        for policy in [
            [[-1], [0, 0], [0, 0]],  # No rejection at zero.
            [[0], [0, -1], [0, 0]],  # First prefix is capped at zero.
            [[0], [1, 0], [0, 0]],  # Cannot jump back to the same stage.
            [[0], [0, 0], [0]],
        ]:
            with self.assertRaises(ValueError):
                frontier.objective(*args, weights, policy)

    def test_fixed_width_integer_never_corrupts_bounds(self):
        args = (29, 14, [9, 14, 19], [1, 5, 9, 14, 28])
        expected = frontier.certify(*args, 1, 4)
        try:
            actual = frontier.certify(*args, frontier.np.int64(1), 4)
        except (TypeError, ValueError):
            return  # Explicit rejection is also safe.
        self.assertEqual(actual, expected)
