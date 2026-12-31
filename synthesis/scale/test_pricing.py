"""Small exact placement, path and decision-tree checks for priced repair."""
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
import unittest

from pricing import Bounds, costs


def enumerate_paths(k, d, q, tariff):
    n = max(tariff)
    paths = [(*cuts, n) for r in range(len(tariff))
             for cuts in combinations(sorted(tariff)[:-1], r)]
    # Bill all batches through the first boundary reaching each possible rank.
    bills = []
    for path in paths:
        by_rank = [0]
        for u, v in zip((0, *path), path):
            by_rank.extend([by_rank[-1] + tariff[v-u]] * (v-u))
        bills.append(by_rank)
    cheapest = [min(values) for values in zip(*bills)]
    lower_ranks, outside_ranks = [], []
    for a in range(d+1):
        for b in range(a, n-k+1):
            ranks = []
            old = combinations(range(1, k+1), k-a)
            other = combinations(range(1, n-k+1), b)
            for inside, outside in product(old, other):
                if a == b == d:
                    lower_ranks.append(max(inside, default=0) + max(outside, default=0))
                ranks.append(k + (outside[a-1] if a else 0))
            outside_ranks.append(ranks)

    def mean(prices, ranks):
        return (1-q)*prices[n] + q*F(sum(prices[r] for r in ranks), len(ranks))

    return Bounds(mean(cheapest, lower_ranks),
                  min(mean(b, lower_ranks) for b in bills),
                  min(max(mean(b, r) for r in outside_ranks) for b in bills),
                  cheapest[n])


def best_tree(k, d, q, tariff):
    """Best Bayes cost via arbitrary identity subsets and adaptive batch lengths.

    Half of the test mixture can be an all-correct pass. The remaining mass
    places exactly d outside errors uniformly, with k-d among the old items.
    """
    n = max(tariff)
    failures = [frozenset(a + b) for a in combinations(range(k), k-d)
                for b in combinations(range(k, n), d)]
    prior = {e: q/len(failures) for e in failures}
    prior[frozenset()] = 1-q

    @cache
    def visit(unseen, cases):
        if not unseen or len(cases[0] - unseen) >= k:
            return 0
        mass = sum(prior[e] for e in cases)
        options = []
        for size in tariff:
            for batch in combinations(unseen, size):
                read = frozenset(batch)
                outcomes = {}
                for errors in cases:
                    outcomes.setdefault(errors & read, []).append(errors)
                future = sum(visit(unseen - read, tuple(group)) for group in outcomes.values())
                options.append(mass*tariff[size] + future)
        return min(options)

    return visit(frozenset(range(n)), tuple(prior))


class PriceTests(unittest.TestCase):
    def test_all_small_partitions(self):
        for n in range(1, 7):
            for k in range(1, n+1):
                for d in range(min(k, n-k)+1):
                    for step in range(1, n+1):
                        if n % step:
                            continue
                        # Nonmonotone prices test paths that skip a costly length.
                        tariff = {s: (5*s+2) % 9 for s in range(step, n+1, step)}
                        for q in (F(0), F(1, 2), F(1)):
                            r = costs(k, d, q, tariff)
                            self.assertEqual(r, enumerate_paths(k, d, q, tariff))
                            self.assertEqual(sorted(r), list(r))
                            self.assertGreaterEqual(r.fixed_lower, (1-F(d, k))*r.upper)

    def test_unrestricted_bayes_trees(self):
        for n in range(1, 6):
            for k in range(1, n+1):
                for d in range(min(k, n-k)+1):
                    for price in ({s: 1+s for s in range(1, n+1)},
                                  {s: 1+(3*s) % 7 for s in range(1, n+1)}):
                        q = F(1, 2)
                        r = costs(k, d, q, price)
                        actual = best_tree(k, d, q, price)
                        self.assertLessEqual(r.adaptive_lower, actual)
                        self.assertLessEqual(actual, r.upper)

    def test_invalid_inputs(self):
        for args in ((1, 0, 0, {}), (0, 0, 0, {1: 1}), (1, 2, 1, {2: 1}),
                     (1, 0, 2, {2: 1}), (1, 0, 1, {1: 1, 3: 2}), (1, 0, 1, {1: -1})):
            with self.assertRaises(ValueError):
                costs(*args)


if __name__ == "__main__":
    unittest.main()
