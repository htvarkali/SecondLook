"""Exact small hierarchical search games, enumerated without tree-polynomial code."""
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
import unittest


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def bayes(hit_sets, price, weight):
    """Minimize the unnormalized product-prior bill over adaptive probe trees."""
    @cache
    def optimum(possible):
        if not possible or possible == (0,):
            return 0
        mass = sum(weight[h] for h in possible)
        candidates = []
        for bit in price:
            yes = tuple(h ^ bit for h in possible if h & bit)
            if not yes:  # A known miss never helps.
                continue
            no = tuple(h for h in possible if not h & bit)
            # Stripping this hit removes its price from every child weight.
            candidates.append(price[bit]*(mass + optimum(yes)) + optimum(no))
        return min(candidates)

    return Q(optimum(hit_sets), sum(weight[h] for h in hit_sets))


class HierarchyChecks(unittest.TestCase):
    def check_game(self, prices, rank, quotas=(), first_law=None):
        full = (1 << len(prices))-1
        price = {1 << i: c for i, c in enumerate(prices)}
        weight = [prod(price[b] for b in bits(s)) for s in range(full+1)]
        limits = [(sum(1 << i for i in group), cap) for group, cap in quotas]
        feasible = tuple(d for d in range(full+1) if d.bit_count() <= rank
                         and all((d & group).bit_count() <= cap for group, cap in limits))
        self.assertEqual(max(map(int.bit_count, feasible)), rank)
        # Check the inclusion lemma directly on all sizes, before any probes.
        levels = [[d for d in feasible if d.bit_count() == j] for j in range(rank+1)]
        inverse = [Q(1, w) for w in weight]
        for bit in price:
            inclusion = [sum(inverse[d] for d in level if d & bit)
                         / sum(inverse[d] for d in level) for level in levels]
            self.assertEqual(inclusion, sorted(inclusion))

        @cache
        def saving(family):
            r = max(map(int.bit_count, family))
            layers = [Q(0)]*(r+1)
            for d in family:
                layers[d.bit_count()] += inverse[d]
            return layers[r-1]/layers[r] if r else Q(0)

        @cache
        def bills(active, family, need):
            """One common query law per history, replayed on every feasible miss set."""
            r = max(map(int.bit_count, family))
            self.assertEqual(need, active.bit_count()-r)
            if not need:
                return dict.fromkeys(family, Q(0))
            bases = tuple(d for d in family if d.bit_count() == r)
            hit = {b: tuple(d for d in family if not d & b) for b in bits(active)}
            miss = {b: tuple(d ^ b for d in family if d & b) for b in bits(active)}
            for b in bits(active):
                if not miss[b]:  # A loop still needs a physical probe.
                    child = bills(active ^ b, hit[b], need-1)
                    return {d: price[b]+child[d] for d in family}
                if all(d & b for d in bases):  # Discard a coloop without observing it.
                    self.assertEqual(hit[b], miss[b])
                    child = bills(active ^ b, hit[b], need)
                    return {d: child[d & ~b] for d in family}

            delta = {b: saving(hit[b])-saving(miss[b]) for b in bits(active)}
            self.assertGreaterEqual(min(delta.values()), 0)
            zero = next((b for b, gap in delta.items() if not gap), None)
            mass = {zero: Q(1)} if zero else {b: 1/gap for b, gap in delta.items()}
            total = sum(mass.values())
            if active == full and first_law is not None:
                self.assertEqual([mass.get(b, 0)/total for b in price], first_law)
            result = dict.fromkeys(family, Q(0))
            for b, numerator in mass.items():
                prob = numerator/total
                yes = bills(active ^ b, hit[b], need-1)
                no = bills(active ^ b, miss[b], need)
                for d in family:
                    continuation = no[d ^ b] if d & b else yes[d]
                    result[d] += prob*(price[b]+continuation)
            target = sum(price[b] for b in bits(active))-saving(family)
            for d, cost in result.items():
                if d.bit_count() == r:
                    self.assertEqual(cost, target)
                elif not zero:
                    self.assertLessEqual(cost, target-(r-d.bit_count())/total)
            return result

        # Compute the dual in the complementary hit coordinates, counting each
        # extension only once, even when several bases generate it.
        exact = tuple(full ^ d for d in feasible if d.bit_count() == rank)
        shadow = {h | b for h in exact for b in bits(full ^ h)}
        dual = Q(sum(weight[h] for h in shadow), sum(weight[h] for h in exact))
        self.assertEqual(saving(feasible), dual)
        value = sum(prices)-dual
        self.assertEqual(bayes(exact, price, weight), value)
        actual = bills(full, feasible, len(prices)-rank)
        for d in feasible:
            if d.bit_count() == rank:
                self.assertEqual(actual[d], value, d)
            else:
                self.assertLessEqual(actual[d], value, d)
        return value

    def test_uniform_and_forced_coordinates(self):
        for n in range(6):
            for rank in range(n+1):
                self.check_game((2, 5, 3, 11, 7)[:n], rank)
        # The first two items must hit and the others may all be misses.
        self.check_game((2, 17, 23, 1, 4), 3, [((0, 1), 0)])
        # A coloop, a loop and a nontrivial residual search.
        self.check_game((31, 2, 5, 11, 1), 2, [((1, 2, 3, 4), 1), ((2,), 0)])

    def test_sibling_and_nested_caps(self):
        for a, b, c in product(range(3), range(1, 4), range(3)):
            quotas = [((0, 2), a), ((0, 1, 2), b), ((3, 4), c)]
            capacity = min(a+1, b)+c
            for rank in range(1, min(capacity, 4)+1):
                with self.subTest(quotas=quotas, rank=rank):
                    self.check_game((1, 43, 7, 2, 3), rank, quotas)

    def test_three_nested_levels(self):
        quotas = [(range(2), 1), (range(4), 2), (range(6), 3)]
        for prices in [(1,)*8, (Q(1, 1000), 2, 5, 31, Q(7, 3), 1, 11, 103)]:
            self.check_game(prices, 4, quotas)

    def test_six_location_example(self):
        quotas = [(range(2), 1), (range(4), 2)]
        first_law = [Q(x, 646) for x in (180, 180, 98, 98, 45, 45)]
        self.assertEqual(self.check_game((1,)*6, 3, quotas, first_law), 5)

    def test_crossing_groups_break_shadow_equality(self):
        # Forbid every cross-pair of misses. The only exact hit sets are 0011 and 1100.
        exact = (3, 12)
        shadow = {h | b for h in exact for b in bits(15 ^ h)}
        self.assertEqual(Q(len(shadow), len(exact)), 2)
        bill = bayes(exact, dict.fromkeys(bits(15), 1), [1]*16)
        self.assertEqual(4-bill, Q(3, 2))


if __name__ == '__main__':
    unittest.main()
