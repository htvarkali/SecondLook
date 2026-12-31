"""Cross-check the reverse-convolution planner against exhaustive adaptive search."""
from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from math import prod
import unittest

if __package__:
    from .hierarchy import plan
else:
    from hierarchy import plan


def oracle(prices):
    """Enumerate adaptive first actions under the product-weighted exact prior."""
    @cache
    def solve(exact):
        active = sorted(frozenset().union(*exact))
        if not active:
            return Q(0), {}
        weights = {x: prod((prices[i] for i in x), start=Q(1)) for x in exact}
        totals, gaps, forced = [], {}, []
        for i in active:
            yes = tuple(x - {i} for x in exact if i in x)
            no = tuple(x for x in exact if i not in x)
            hit_bill = solve(yes)[0]
            if not no:
                forced.append(i)
                totals.append(prices[i]+hit_bill)
                continue
            miss_bill = solve(no)[0]
            p = sum(weights[x] for x in no)/sum(weights.values())
            totals.append(prices[i]+p*miss_bill+(1-p)*hit_bill)
            gaps[i] = miss_bill-hit_bill

        # Derive the probe law from independently optimized child bills.
        if forced:
            return min(totals), {forced[0]: Q(1)}
        for i, gap in gaps.items():
            if not gap:
                return min(totals), {i: Q(1)}
        scale = sum(1/gap for gap in gaps.values())
        return min(totals), {i: 1/(scale*gap) for i, gap in gaps.items()}

    return solve


class PolicyTests(unittest.TestCase):
    def check_panel(self, prices, k, quotas):
        solve = oracle(prices)
        placements = [frozenset(h) for j in range(k, len(prices)+1)
                      for h in combinations(range(len(prices)), j)
                      if all(len(set(group).intersection(h)) >= low for group, low in quotas)]

        def replay(state, possible, need):
            exact = tuple(h for h in possible if len(h) == need)
            self.assertTrue(exact)
            value, law = solve(exact)
            self.assertEqual(state.target, need)
            self.assertEqual(state.value, value)
            self.assertEqual(state.probabilities, law)
            self.assertTrue(all(isinstance(p, Q) and p > 0 for p in law.values()))
            bills = dict.fromkeys(possible, Q(0))
            for i, probability in law.items():
                for hit in (True, False):
                    branch = [h for h in possible if (i in h) == hit]
                    if not branch:
                        continue
                    child = state.observe(i, hit)
                    remaining = [h - {i} for h in branch]
                    continuation = replay(child, remaining, need-hit)
                    for h in branch:
                        bills[h] += probability*(prices[i]+continuation[h - {i}])
            for h, bill in bills.items():
                if len(h) == need:
                    self.assertEqual(bill, value)
                else:
                    self.assertLessEqual(bill, value)
            return bills

        replay(plan(prices, k, quotas), placements, k)

    def test_exhaustive_laws_and_bills(self):
        prices = [Q(1, 7), 3, Q(5, 2), 11]
        for k in range(5):
            self.check_panel(prices, k, [])
        for k in (2, 3):
            self.check_panel(prices+[1], k, [([0, 2], 1), ([1, 3], 1)])
        self.check_panel(prices+[1], 3, [([0, 2], 1), ([0, 1, 2], 2)])
        self.check_panel(prices, 2, [([1, 2, 3], 2), ([2], 1)])

    def test_worked_example_and_observation(self):
        state = plan([1]*6, 3, [(range(2), 1), (range(4), 2)])
        self.assertEqual(state.value, 5)
        law = {i: Q(x, 646) for i, x in enumerate((180, 180, 98, 98, 45, 45))}
        self.assertEqual(state.probabilities, law)
        forced = state.observe(0, False)
        self.assertEqual(forced.probabilities, {1: 1})
        with self.assertRaises(ValueError):
            forced.observe(1, False)
        with self.assertRaises(ValueError):
            forced.observe(0, True)
        self.assertEqual(state.observe(0, True).target, 2)
        self.assertEqual(state.probabilities, law)

    def test_skip_and_duplicate_constraints(self):
        # Location 1 can be skipped. Both surviving labels keep their original ids.
        state = plan([2, 101, 7], 1, [([0, 2], 1), ([2, 0], 0)])
        self.assertEqual(set(state.probabilities), {0, 2})
        self.assertEqual(state.value, 9-Q(14, 9))
        with self.assertRaises(ValueError):
            state.observe(1, False)
        with self.assertRaises(TypeError):
            state.observe(0, 1)
        missed = state.observe(0, False)
        self.assertEqual(missed.probabilities, {2: 1})
        self.assertEqual(missed.value, 7)
        for done in (plan([], 0), missed.observe(2, True), state.observe(0, True)):
            self.assertEqual(done.probabilities, {})
            self.assertEqual(done.value, 0)

    def test_invalid_inputs(self):
        for prices, target, quotas in [
            ([0], 1, []), ([0.25], 1, []), ([1], 2, []), ([1], -1, []),
            ([1], 1, [([1], 1)]), ([1], 1, [([0, 0], 1)]),
            ([1, 2], 1, [([0], 1), ([1], 1)]),
            ([1, 2, 3], 2, [([0, 1], 1), ([1, 2], 1)]),
        ]:
            with self.subTest(prices=prices, target=target, quotas=quotas):
                with self.assertRaises(ValueError):
                    plan(prices, target, quotas)


if __name__ == "__main__":
    unittest.main()
