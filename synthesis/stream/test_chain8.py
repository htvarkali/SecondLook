"""Exact finite checks for Section 3 of SHARED.md using actual checkpoint times. Standard library only."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import ceil, prod, sqrt
import unittest


class Calendar:
    """Truth IDs are positive, the sentinel is zero and dummies are negative."""

    def __init__(self, n, m, r):
        self.n, self.m, self.r = n, m, r
        self.scale = [r**(m-i-1) for i in range(m)]
        self.columns = []
        self.first = []
        self.repairs = []
        old = [0]
        for i, scale in enumerate(self.scale):
            rows = list(range(i*n+1, (i+1)*n+1))
            times = []
            for j, truth in enumerate(rows, 1):
                count = ceil(n*n*scale*max(r, Q(min(j+1, n), n)))
                self.columns.extend(range(-1, -count-1, -1))
                self.columns.append(truth)
                times.append(len(self.columns))
            self.first.append(times)
            self.repair(old)
            old = rows
        self.columns.extend(range(-1, -n*n-1, -1))
        self.repair(old)
        self.paths = [ks for length in range(m+1)
                      for ks in product(range(1, n+1), repeat=length)]
        self.tables = {ks: self.replay(ks) for ks in self.paths}
        self.error = Q(4*m, n)+Q(m+1, n*n)

    def repair(self, truths):
        times = []
        for truth in truths:
            self.columns.append(truth)
            times.append(len(self.columns))
        self.repairs.append(times)

    def replay(self, ks):
        """The full observed table is specified by its set of wrong truths."""
        introductions = {self.first[i][k-1] for i, k in enumerate(ks)}
        wrong = {0}
        tables = [frozenset(wrong)]
        for t, column in enumerate(self.columns, 1):
            if t in introductions:
                wrong.add(column)
            else:
                wrong.discard(column)
            tables.append(frozenset(wrong))
            if not wrong:
                break
        return tables

    def deadline(self, t, wrong):
        # Every failed truth must be touched again before a possible pass.
        return 1+max(self.columns.index(column, t) for column in wrong)

    def comparator(self, ks):
        """Return the proposed physical cuts and their lower-cell charge P."""
        cuts = [self.first[i][k-1] for i, k in enumerate(ks)]
        old = ks[-1] if ks else 1
        cuts.append(self.repairs[len(ks)][old-1])
        price = sum(self.scale[i]*max(self.r, Q(k-1, self.n))
                    for i, k in enumerate(ks))
        price += self.scale[len(ks)] if len(ks) < self.m else 1
        return cuts, price

    def hindsight(self, ks):
        tables = self.tables[ks]
        best = [0]*len(tables)
        for t in reversed(range(len(tables)-1)):
            last = self.deadline(t, tables[t])
            seen = set()
            options = []
            for s in range(t+1, last+1):
                seen.add(self.columns[s-1])
                options.append(len(seen)+best[s])
            best[t] = min(options)
        return best[0]

    def causal(self, weights=None, penalties=None, dummy_only=False):
        """Minimize expected bill or worst bill less a path-dependent penalty.

        Work in column units. Every next time up to the current table's
        deadline is an option. Only the observed table can split a group.
        """
        @cache
        def value(t, paths):
            wrong = self.tables[paths[0]][t]
            if not wrong:
                if weights is not None:
                    return 0
                return max(-penalties[ks] for ks in paths)
            mass = sum(weights[ks] for ks in paths) if weights is not None else 1
            seen = set()
            options = []
            for s in range(t+1, self.deadline(t, wrong)+1):
                column = self.columns[s-1]
                if not dummy_only or column < 0:
                    seen.add(column)
                groups = defaultdict(list)
                for ks in paths:
                    groups[self.tables[ks][s]].append(ks)
                branches = [value(s, tuple(group)) for group in groups.values()]
                future = sum(branches) if weights is not None else max(branches)
                options.append(mass*len(seen)+future)
            return min(options)

        return value(0, tuple(self.paths))

    def law(self, p):
        def mass(k):
            return min(p, Q(k, self.n))-min(p, Q(k-1, self.n))

        return {ks: prod(mass(k) for k in ks)*(1-p if len(ks) < self.m else 1)
                for ks in self.paths}


class ChainChecks(unittest.TestCase):
    def test_repairs_comparator_and_hindsight(self):
        for n, m, r in [(2, 3, Q(1, 4)), (3, 2, Q(2, 3)), (4, 2, Q(3, 5)),
                        (5, 1, Q(1, 3))]:
            game = Calendar(n, m, r)
            for ks, tables in game.tables.items():
                cuts, estimate = game.comparator(ks)
                self.assertEqual(cuts[-1], len(tables)-1)
                self.assertFalse(tables[-1])
                self.assertTrue(all(tables[:-1]))
                bill = 0
                t = 0
                for s in cuts:
                    self.assertLess(t, s)
                    self.assertLessEqual(s, game.deadline(t, tables[t]))
                    bill += len(set(game.columns[t:s]))
                    t = s
                self.assertLessEqual(game.hindsight(ks), bill)
                self.assertLessEqual(Q(bill, n*n), estimate+game.error)

    def test_random_prior_on_all_snapshot_times(self):
        for n, m, r, p in [(2, 3, Q(1, 4), Q(3, 4)),
                            (3, 2, Q(3, 10), Q(7, 10)),
                            (4, 2, Q(3, 5), Q(4, 5))]:
            game = Calendar(n, m, r)
            law = game.law(p)
            self.assertEqual(sum(law.values()), 1)
            # Even deleting all truth prices preserves the numerator bound.
            dummy = game.causal(weights=law, dummy_only=True)
            actual = game.causal(weights=law)
            optimum = sum(mass*game.hindsight(ks) for ks, mass in law.items())
            stages = sum(a*p**i for i, a in enumerate(game.scale))
            lower = stages+p**m
            upper = (1-p+(p*p+r*r)/2)*stages+p**m+game.error
            self.assertGreaterEqual(dummy, n*n*lower)
            self.assertGreaterEqual(actual, dummy)
            self.assertLessEqual(optimum, n*n*upper)
            self.assertGreaterEqual(actual/optimum, lower/upper)
            self.assertLessEqual(actual, 2*optimum)
            if n >= 3:
                self.assertGreater(actual, optimum)

    def test_deterministic_adversary_on_all_snapshot_times(self):
        for n, m, u in [(2, 3, Q(7, 10)), (3, 2, Q(2, 3)), (4, 2, Q(3, 4))]:
            ratio = 1+u
            r = u/ratio**2
            game = Calendar(n, m, r)
            h = -u
            for _ in range(m):
                h = (1-u+h/ratio)/r
            guarantee = r**m*h
            ideal = {ks: ratio*n*n*game.comparator(ks)[1] for ks in game.paths}
            physical = {ks: ratio*game.hindsight(ks) for ks in game.paths}
            self.assertGreaterEqual(game.causal(penalties=ideal, dummy_only=True),
                                    n*n*guarantee)
            self.assertGreaterEqual(game.causal(penalties=physical),
                                    n*n*(guarantee-ratio*game.error))

    def test_all_bid_lists_against_all_activation_indices(self):
        # n=9 includes equality at r=2/9 for u=1/2, plus single-bid lists.
        n = 9
        for u in [Q(1, 2), Q(3, 4)]:
            ratio = 1+u
            r = u/ratio**2
            for choices in product((False, True), repeat=n-1):
                bids = [j for j, use in enumerate(choices, 1) if use]+[n]
                inactive = Q(sum(bids), n)-ratio
                active = []
                for k in range(1, n+1):
                    stop = next(i for i, x in enumerate(bids) if x >= k)
                    bill = Q(sum(bids[:stop+1]), n)
                    active.append(bill-ratio*max(r, Q(k-1, n)))
                for h in [-u, -u/2, Q(0), Q(1, 4)]:
                    worst = max(inactive, max(active)+h)
                    self.assertGreaterEqual(worst, 1-u+h/ratio)

    def test_limits(self):
        p = 1/sqrt(2)
        r = 1-p
        m = 60
        stages = sum(r**(m-i-1)*p**i for i in range(m))
        limit = (stages+p**m)/((1-p+(p*p+r*r)/2)*stages+p**m)
        self.assertAlmostEqual(limit, sqrt(2), places=12)
        lo = Q(7548776662, 10**10)
        hi = Q(7548776663, 10**10)
        self.assertLess(lo**2*(1+lo), 1)
        self.assertGreater(hi**2*(1+hi), 1)
        h = -lo
        r = lo/(1+lo)**2
        for _ in range(32):
            following = (1-lo+h/(1+lo))/r
            self.assertGreater(following, h)
            h = following
        self.assertGreater(h, 0)


if __name__ == "__main__":
    unittest.main()
