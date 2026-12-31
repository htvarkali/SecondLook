"""Exact small games for universal search and interval-restricted placements."""
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, prod
import unittest


@cache
def elementary(prices, j):
    return sum(prod(selection) for selection in combinations(prices, j))


def ratio(prices, j):
    return Fraction(elementary(prices, j+1), elementary(prices, j))


def coins(prices):
    """Enumerate the same threshold vectors for every possible hidden set."""
    laws = []
    for n, price in enumerate(prices):
        q = [ratio(prices[:n], j) for j in range(n+1)]
        cdf = [0, *((price+y)/(price+x) for x, y in zip(q, q[1:])), 1]
        laws.append(list(enumerate(b-a for a, b in zip(cdf, cdf[1:]))))
    for draw in product(*laws):
        yield tuple(j for j, _ in draw), prod(p for _, p in draw)


def cut(order, hits, requested):
    """Prefix length through requested hits, or the entire order if unavailable."""
    if not requested:
        return 0
    for length, index in enumerate(order, 1):
        if hits & (1 << index):
            requested -= 1
            if not requested:
                return length
    return len(order)


def insertion(draw, hits, offset=0):
    order = []
    for index, j in enumerate(draw, offset):
        order.insert(cut(order, hits, j), index)
    return order


def cost(prices, order, hits, requested):
    return sum(prices[i] for i in order[:cut(order, hits, requested)])


def interval(old, exterior, k, b, d):
    classes = range(b, d+1)
    u = {a: elementary(old, k-a)*elementary(exterior, a) for a in classes}
    g = {a: ratio(exterior, a) for a in classes}
    f = {a: ratio(old, k-a) for a in classes}
    saving = (u[b]*f[b] + sum(u[a]*g[a] for a in classes)) / sum(u.values())
    tails = {b: Fraction(1), d+1: Fraction(0)}
    for j in range(b+1, d+1):
        tails[j] = sum(u[a]*(saving-g[a]) for a in range(j, d+1)) / (u[j]*f[j])
    return saving, {a: tails[a]-tails[a+1] for a in classes}


def bayes(prices, weights, k):
    """Optimize every adaptive probe under the prior, with no ordering restrictions."""
    @cache
    def bill(unseen, possible, need):
        if not possible or not need:
            return 0
        mass = sum(weights[h] for h in possible)
        choices = []
        for i, price in enumerate(prices):
            bit = 1 << i
            if unseen & bit:
                yes = tuple(h for h in possible if h & bit)
                no = tuple(h for h in possible if not h & bit)
                choices.append(price*mass + bill(unseen ^ bit, yes, need-1)
                               + bill(unseen ^ bit, no, need))
        return min(choices)

    value = bill((1 << len(prices))-1, tuple(weights), k)
    return Fraction(value, sum(weights.values()))


class UniversalChecks(unittest.TestCase):
    def test_simultaneous_equalization_and_coupling(self):
        fixtures = [c for n in range(1, 5)
                    for c in combinations_with_replacement((1, 2, 7), n)]
        fixtures += [(1, 1, 1, 21, 21), (1, 2, 3, 5, 8)]
        for prices in fixtures:
            n = len(prices)
            masks = range(1 << n)
            expected = [Fraction(0) for _ in masks]
            mass = 0
            for draw, probability in coins(prices):
                self.assertGreaterEqual(probability, 0)
                mass += probability
                orders = [insertion(draw, h) for h in masks]
                bills = [[cost(prices, orders[h], h, j) for j in range(n+2)] for h in masks]
                for h in masks:
                    expected[h] += probability*bills[h][h.bit_count()]
                    for i in range(n):
                        larger = h | (1 << i)
                        if larger == h:
                            continue
                        # Flipping a bit cannot affect any probe before observing it.
                        end = orders[h].index(i)+1
                        self.assertEqual(orders[h][:end], orders[larger][:end])
                        self.assertTrue(all(a <= b for a, b in zip(bills[larger], bills[h])))
            self.assertEqual(mass, 1)
            for h in masks:
                self.assertEqual(expected[h], sum(prices)-ratio(prices, h.bit_count()))

    def test_fixed_order_obstruction(self):
        prices = (1, 1, 1, 21, 21)
        # Independently recover the first price from every permutation's savings.
        for order in permutations(range(5)):
            alternating = sum((-1)**h.bit_count() *
                              (sum(prices)-cost(prices, order, h, h.bit_count()))
                              for h in range(32))
            self.assertEqual(alternating, prices[order[0]])
        required = sum((-1)**s*comb(5, s)*ratio(prices, s) for s in range(6))
        self.assertEqual(required, Fraction(-4965, 7163))
        self.assertLess(required, min(prices))

    def check_game(self, old, exterior, k, b, d):
        prices = old+exterior
        m = len(old)
        values = {h: Fraction(0) for h in range(1 << len(prices))
                  if h.bit_count() >= k and (h >> m).bit_count() >= b
                  and (h & ((1 << m)-1)).bit_count() >= k-d}
        weights = {h: prod(c for i, c in enumerate(prices) if h & (1 << i))
                   for h in values if h.bit_count() == k}
        saving, quotas = interval(old, exterior, k, b, d)
        target = sum(prices)-saving
        self.assertEqual(sum(quotas.values()), 1)
        self.assertGreaterEqual(min(quotas.values()), 0)
        self.assertEqual(target, bayes(prices, weights, k))
        shadow = {h | (1 << i) for h in weights for i in range(len(prices))
                  if not h & (1 << i)}
        self.assertEqual(saving*sum(weights.values()),
                         sum(prod(c for i, c in enumerate(prices) if h & (1 << i))
                             for h in shadow))

        # Replay the three stages probe by probe even when a group runs out.
        for (x, px), (y, py), (quota, pq) in product(coins(old), coins(exterior), quotas.items()):
            bills = {}
            for h in values:
                inside = insertion(x, h)
                outside = insertion(y, h, m)
                split = cut(outside, h, quota)
                order = outside[:split]+inside+outside[split:]
                bills[h] = cost(prices, order, h, k)
                values[h] += px*py*pq*bills[h]
            for h, bill in bills.items():
                for i in range(len(prices)):
                    self.assertLessEqual(bills[h | (1 << i)], bill)
        for h, value in values.items():
            if h in weights:
                self.assertEqual(value, target)
            else:
                self.assertLessEqual(value, target)

    def test_interval_saddle_and_surplus(self):
        for old, exterior in [((), (1, 3)), ((1, 2), ()), ((1,), (2, 4, 9)),
                              ((2, 3, 8), (1, 1)), ((1, 4, 5), (2, 3, 7))]:
            for k in range(1, len(old)+len(exterior)+1):
                for b in range(max(k-len(old), 0), min(k, len(exterior))+1):
                    for d in range(b, min(k, len(exterior))+1):
                        with self.subTest(old=old, exterior=exterior, k=k, b=b, d=d):
                            self.check_game(old, exterior, k, b, d)

    def test_old_first_bound(self):
        groups = [c for n in range(5) for c in combinations_with_replacement((1, 3, 21), n)]
        for old, exterior in product(groups[1:], groups):
            k = len(old)
            for d in range(min(k, len(exterior))+1):
                saving, _ = interval(old, exterior, k, 0, d)
                gap = (k+1)*(saving-ratio(exterior, d))
                limit = d*max(old+exterior)
                self.assertGreaterEqual(gap, 0)
                self.assertLessEqual(gap, limit)
                if d == min(k, len(exterior)) and len(set(old+exterior)) == 1:
                    self.assertEqual(gap, limit)


if __name__ == '__main__':
    unittest.main()
