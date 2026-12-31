"""Exact synthetic checks for LOCALITY.md. No data files or trained models."""
from collections import Counter
from itertools import combinations, product
import unittest


def cost(schedule, first, gaps):
    last = {}
    total = 0
    for t, rows in enumerate(schedule):
        for row in rows:
            total += gaps[t-last[row]-1] if row in last else first
            last[row] = t
    return total


def prefix(schedule):
    return tuple(set(range(len(rows))) for rows in schedule)


def excess(schedule, first, gaps):
    """Evaluate the window expression independently of the visit-by-visit bill."""
    horizon = len(schedule)-1
    distinct = len(set.union(*schedule))
    total = (first-gaps[-1])*(distinct-max(map(len, schedule)))
    slopes = [b-a for a, b in zip(gaps, gaps[1:])] + [0]
    for k in range(2, horizon+1):
        weight = slopes[k-2]-slopes[k-1]
        for u in range(horizon+k):
            window = schedule[max(0, u-k+1):u+1]
            total += weight*(len(set.union(*window))-max(map(len, window)))
    return total


def schedules(n, horizon):
    choices = [set(rows) for size in range(n+1) for rows in combinations(range(n), size)]
    return product(choices, repeat=horizon+1)


def search(errors, adaptive):
    """Two-row tiles, two errors to reject, and a full scan on a pass."""
    order = list(range(5))
    visits = []
    for bad in errors:
        seen = set()
        while len(seen) < len(order):
            unseen = [i for i in order if i not in seen]
            if adaptive and seen & bad:
                unseen.reverse()
            seen.update(unseen[:2])
            if len(seen & bad) >= 2:
                break
        visits.append(seen)
        if len(seen & bad) < 2:
            break
        if adaptive:
            order.sort(key=lambda i: i not in (seen & bad))
    return visits + [set() for _ in range(len(errors)-len(visits))]


class LocalityTests(unittest.TestCase):
    def test_identity_and_minimum(self):
        for n, horizon in [(3, 3), (2, 5)]:
            for schedule in schedules(n, horizon):
                baseline = prefix(schedule)
                for first, gaps in [(10, (1, 5, 7, 8, 9)), (3, (7, 3, 5, 2, 4))]:
                    prices = gaps[:horizon]
                    delta = cost(schedule, first, prices)-cost(baseline, first, prices)
                    self.assertEqual(delta, excess(schedule, first, prices))
                    if first == 10:
                        self.assertGreaterEqual(delta, 0)

    def test_iff_on_price_grid(self):
        pairs = [(s, prefix(s)) for s in schedules(2, 3)]
        for first, a, b, c in product(range(4), repeat=4):
            gaps = (a, b, c)
            optimal = all(cost(p, first, gaps) <= cost(s, first, gaps) for s, p in pairs)
            self.assertEqual(optimal, first >= c and b-a >= c-b >= 0, (first, gaps))

    def test_necessity_witnesses(self):
        gaps = (5, 2, 6, 1, 4, 8)
        first = 3

        def difference(visits):
            schedule = tuple(visits.get(i, set()) for i in range(len(gaps)+1))
            return cost(schedule, first, gaps)-cost(prefix(schedule), first, gaps)

        for g, price in enumerate(gaps, 1):
            self.assertEqual(difference({0: {0}, g: {1}}), first-price)
            for x in range(1, g):
                self.assertEqual(difference({0: {0, 1}, g-x: {0}, g: {1}}),
                                 price-gaps[x-1])
            if 2 <= g < len(gaps):
                delta = difference({0: {0, 1}, 1: {0}, g: {1}, g+1: {0, 1}})
                self.assertEqual(delta, 2*price-gaps[g-2]-gaps[g])

    def test_rerank_after_full_panels(self):
        schedule = ({0}, {0, 1, 2}, {2}, set(), {1, 2}, {0, 1, 2}, {1})
        prices = (25, (1, 7, 12, 16, 19, 21))
        self.assertEqual(cost(schedule, *prices), cost(prefix(schedule), *prices))

    def test_exchangeable_search(self):
        placements = [list(map(set, combinations(range(5), e))) for e in (2, 3, 1, 4)]
        counts = [Counter(), Counter()]
        bills = [0, 0]
        for errors in product(*placements):
            for policy in (0, 1):
                visits = search(errors, policy)
                counts[policy][tuple(map(len, visits))] += 1
                bills[policy] += cost(visits, 8, (1, 4, 5))
        self.assertEqual(counts[0], counts[1])
        self.assertLess(bills[0], bills[1])


if __name__ == "__main__":
    unittest.main()
