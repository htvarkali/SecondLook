"""Exact synthetic checks for LEVELS.md. Run alongside test_shared8.py."""
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, permutations, product
from math import prod
import unittest

from test_shared8 import block_saving, shadow_ratio, symmetric


def quotas(a, split, q, high, low):
    """Return all suffix bounds relative to L-q*low and the minimizing quota law."""
    left, right = a[:split], a[split:]
    b, d = max(0, q-len(right)), min(q, split)
    weight, f, g = {}, {}, {}
    for r in range(b, d+1):
        x, y = symmetric(left, r), symmetric(right, q-r)
        weight[r] = x*y
        f[r] = symmetric(left, r-1)/x
        g[r] = symmetric(right, q-r-1)/y
    total = adjusted = Q(0)
    bound = {}
    for r in range(d, b-1, -1):
        total += weight[r]
        adjusted += weight[r]*(g[r]-(high-low)*r)
        bound[r] = (adjusted+weight[r]*f[r])/total
    u = min(bound, key=bound.get)
    tails = {d+1: Q(0)}
    for r in range(d, b-1, -1):
        tails[r] = (Q(1) if r <= u else
                    (bound[u]+(high-low)*r-g[r]*(1-tails[r+1]))/f[r])
    return bound, {j: tails[j]-tails[j+1] for j in range(b, d+1)}


def prefix(order, sound, needed):
    if not needed:
        return 0
    for n, i in enumerate(order, 1):
        needed -= i in sound
        if not needed:
            return n
    return len(order)


@cache
def thresholds(indices, prices):
    """Insertion thresholds for the universal ordering, in increasing price order."""
    levels = []
    seen = ()
    for i in sorted(indices, key=prices.__getitem__):
        ratio = [symmetric(seen, j+1)/symmetric(seen, j) for j in range(len(seen)+1)]
        c = prices[i]
        cdf = [0, *((c+y)/(c+x) for x, y in zip(ratio, ratio[1:])), 1]
        levels.append([(i, j, v-u) for j, (u, v) in enumerate(zip(cdf, cdf[1:]))])
        seen += (c,)
    return tuple((tuple((i, j) for i, j, _ in coin), prod(p for _, _, p in coin))
                 for coin in product(*levels))


def universal(coin, sound):
    order = []
    for i, j in coin:
        order.insert(prefix(order, sound, j), i)
    return order


def visits(prices, split, q, law, sound):
    """Replay the three stages, counting only actual full-quota visits."""
    m = len(prices)
    result = [Q(0)]*m
    for (x, px), (y, py) in product(thresholds(range(split), prices),
                                   thresholds(range(split, m), prices)):
        left, right = universal(x, sound), universal(y, sound)
        for j, p in law.items():
            stop = prefix(right, sound, len(right)-q+j)
            order = right[:stop]+left+right[stop:]
            for i in order[:prefix(order, sound, m-q)]:
                result[i] += p*px*py
    return result


class LevelChecks(unittest.TestCase):
    def panel(self, blocks, k, split, q):
        blocks = tuple(tuple(map(Q, group)) for group in blocks)
        m = len(blocks)
        a, private, misses = [], [], []
        for group, cap in zip(blocks, k):
            x = tuple(1/c for c in group)
            a.append(symmetric(x, cap+1)/symmetric(x, cap))
            private.append(symmetric(x, cap-1)/symmetric(x, cap))
            misses.append([frozenset(mask) for size in range(cap+2)
                           for mask in combinations(range(len(group)), size)])
        high, low = private[0], private[-1]
        self.assertGreaterEqual(high, low)
        self.assertEqual(private, [high]*split + [low]*(m-split))
        prices = tuple(1/v for v in a)
        bound, law = quotas(a, split, q, high, low)
        self.assertEqual(sum(law.values()), 1)
        self.assertGreaterEqual(min(law.values()), 0)
        base = sum(private)-q*low
        optimum = base+min(bound.values())
        cost = {(i, j): c for i, group in enumerate(blocks) for j, c in enumerate(group)}
        families = {u: set() for u in bound}

        @cache
        def full(sound):
            return visits(prices, split, q, law, sound)

        worst = sum(cost.values())
        for placement in product(*misses):
            sound = frozenset(i for i, mask in enumerate(placement) if len(mask) <= k[i])
            if len(sound) < m-q:
                continue
            saving = Q(0)
            for i, p in enumerate(full(sound)):
                h = len(blocks[i])-k[i]
                saving += p*block_saving(blocks[i], h, placement[i])
                saving += (1-p)*block_saving(blocks[i], h-1, placement[i])
            worst = min(worst, saving)
            if sum(map(len, placement)) == sum(k)+q:
                basis = frozenset((i, j) for i, mask in enumerate(placement) for j in mask)
                r = sum(i not in sound for i in range(split))
                for u in families:
                    if r >= u:
                        families[u].add(basis)
        self.assertEqual(worst, optimum)
        for u, family in families.items():
            self.assertEqual(shadow_ratio(family, cost), base+bound[u])
        return optimum, base+bound[min(bound)], law

    def test_interior_suffix(self):
        optimum, all_bases, law = self.panel([(1, 1)]*5+[(2,), (2,)], [1]*5+[0, 0], 5, 2)
        self.assertEqual((optimum, all_bases), (Q(49, 20), Q(103, 42)))
        self.assertEqual(law, {0: 0, 1: Q(1, 20), 2: Q(19, 20)})

    def test_unequal_prices_and_quotas(self):
        # Private guarantees 1/2 and 1/3, with two different effective prices each.
        for q in range(1, 4):
            self.panel([(1, 1), (Q(3, 4), Q(3, 2)), (1, 1, 1), (Q(1, 2), 1)],
                       [1, 1, 1, 1], 2, q)
            self.panel([(1, 1), (1, 1, 1), (2, 2, 2, 2), (1, 4)],
                       [1, 0, 0, 0], 1, q)

    def test_tail_probabilities(self):
        for m in range(2, 12):
            a = [Q((i*i+3)%13+1, i+1) for i in range(m)]
            for split in range(1, m):
                for q in range(1, m):
                    for high in (Q(0), Q(1, 9), Q(1), Q(11)):
                        bounds, law = quotas(a, split, q, high, Q(0))
                        self.assertGreaterEqual(min(law.values()), 0)
                        self.assertEqual(sum(law.values()), 1)
                        if not high:
                            self.assertEqual(min(bounds.values()), bounds[min(bounds)])

    def test_three_level_mixture(self):
        prices = (Q(2),)*6
        a = (Q(1, 2),)*6
        private = (Q(1, 2),)*4+(Q(4, 9), Q(0))
        threshold, q = Q(3, 5), 2
        components = []
        for split, gap in ((5, Q(4, 9)), (4, Q(1, 18))):
            bound, law = quotas(a, split, q, threshold, Q(0))
            self.assertEqual(bound[min(bound)], min(bound.values()))
            self.assertGreaterEqual(list(bound.values()).count(min(bound.values())), 2)
            components.append((gap/threshold, split, law))
        rest = 1-sum(weight for weight, _, _ in components)
        self.assertEqual(rest, Q(1, 6))
        _, equalizer = quotas(a, 4, q, Q(0), Q(0))
        components.append((rest, 4, equalizer))
        for size in range(4, 7):
            for sample in combinations(range(6), size):
                sound = frozenset(sample)
                saving = Q(0)
                for weight, split, law in components:
                    full = visits(prices, split, q, law, sound)
                    saving += weight*sum((1-p)*prices[i]+p*private[i]*(i in sound)
                                         for i, p in enumerate(full))
                self.assertGreaterEqual(saving, Q(328, 135))
                if size == 4:
                    self.assertEqual(saving, Q(328, 135))

    def test_closed_threshold(self):
        for m in range(2, 10):
            a = [Q(i*i+7, 2*i+3) for i in range(m)]
            for q in range(1, m):
                ratio = symmetric(a, q-1)/symmetric(a, q)
                p = [v*symmetric(a[:i]+a[i+1:], q-1)/symmetric(a, q)
                     for i, v in enumerate(a)]
                for split in range(1, m):
                    b, mu = max(0, q-m+split), sum(p[:split])
                    f = symmetric(a[:split], b-1)/symmetric(a[:split], b)
                    threshold = (ratio-f)/(mu-b)
                    self.assertGreaterEqual(threshold, ratio/mu)
                    bound, law = quotas(a, split, q, threshold, Q(0))
                    self.assertEqual(bound[b], min(bound.values()))
                    self.assertEqual(bound[b], bound[b+1])
                    self.assertEqual(law[b], 0)

    def test_best_shadow_over_all_physical_families(self):
        # Within-group prices are unequal and private guarantees take three levels.
        blocks = ((1, 2), (3, 1), (1,), (2,))
        k = (1, 1, 0, 0)
        cost = {(i, j): Q(c) for i, group in enumerate(blocks) for j, c in enumerate(group)}
        a, private = [], []
        for i, group in enumerate(blocks):
            x = tuple(Q(1, c) for c in group)
            a.append(symmetric(x, k[i]+1)/symmetric(x, k[i]))
            private.append(symmetric(x, k[i]-1)/symmetric(x, k[i]))
        classes = list(map(frozenset, combinations(range(4), 2)))
        physical = []
        for deficient in classes:
            choices = [combinations(range(len(group)), k[i]+(i in deficient))
                       for i, group in enumerate(blocks)]
            for misses in product(*choices):
                physical.append(frozenset((i, j) for i, subset in enumerate(misses)
                                          for j in subset))

        def families(items):
            for n in range(1, len(items)+1):
                yield from combinations(items, n)

        def weight(group):
            return prod(a[i] for i in group)

        def closed(family):
            return all((group-{i})|{j} in family for group in family for i in group
                       for j in range(4) if j not in group and private[j] >= private[i])

        def bound(family):
            shadow = {group-{i} for group in family for i in group}
            price = sum(weight(subset) for subset in shadow)
            rebate = sum(weight(group)*sum(private[i] for i in group) for group in family)
            return sum(private)+(price-rebate)/sum(map(weight, family))

        exact = min(shadow_ratio(family, cost) for family in families(physical))
        self.assertEqual(exact, min(bound(f) for f in families(classes)))
        self.assertEqual(exact, min(bound(f) for f in families(classes) if closed(f)))

    def test_visited_set_containment(self):
        prices = tuple(map(Q, (7, 1, 2, 2, 5)))
        groups = range(len(prices))
        for coin, mass in thresholds(groups, prices):
            self.assertGreaterEqual(mass, 0)
            seen = {}
            for size in range(len(prices)+1):
                for sample in combinations(groups, size):
                    sound = frozenset(sample)
                    order = universal(coin, sound)
                    for target in range(len(prices)+2):
                        visited = set(order[:prefix(order, sound, target)])
                        seen[sound, target] = visited
                        for i in sound:
                            self.assertLessEqual(visited, seen[sound-{i}, target])

    def test_distinguished_location_simulation(self):
        prices = tuple(map(Q, (1, 2, 7, 13)))
        total = sum(prices)
        private = symmetric(prices, 2)/total
        for order in permutations(range(len(prices))):
            for n in range(len(prices)+1):
                queried = sum(prices[j] for j in order[:n])/total
                sound = deficient = Q(0)
                for location, c in enumerate(prices):
                    probability = c/total
                    cut = min(n, order.index(location)+1)
                    sound += probability*sum(prices[j] for j in order[cut:])
                    deficient += probability*sum(prices[j] for j in order[n:])
                self.assertEqual(deficient, total*(1-queried))
                self.assertLessEqual(sound, deficient+private*queried)


if __name__ == "__main__":
    unittest.main()
