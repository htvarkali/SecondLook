"""Synthetic checks for SHARED.md. No data, network, or optional dependencies."""
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, permutations, product
from math import factorial, prod, sqrt
import unittest


def symmetric(values, degree):
    if degree < 0:
        return Q(0)
    return sum((prod(c) for c in combinations(values, degree)), Q(0))


@cache
def orders(prices, target):
    """Explicit distribution over a fixed first block and uniform suffix."""
    indices = range(len(prices))
    weights = {}
    for first in combinations(indices, target):
        mass = prod((prices[i] for i in first), start=Q(1))
        rest = [i for i in indices if i not in first]
        for tail in permutations(rest):
            weights[first + tail] = mass / factorial(len(rest))
    total = sum(weights.values())
    return tuple((order, weight/total) for order, weight in weights.items())


@cache
def block_saving(prices, target, missed):
    """Replay every physical probe with a fresh order in this group."""
    mean = Q(0)
    for order, probability in orders(prices, target):
        needed = target
        saved = sum(prices)
        for i in order:
            if not needed:
                break
            saved -= prices[i]
            needed -= i not in missed
        mean += probability * saved
    return mean


def last_mix(p, private, ratio, q):
    """Remove inactive groups, solving a scalar linear equation on each piece."""
    active = set(range(len(p)))
    while True:
        offset = (ratio-sum(p[i]*private[i] for i in active))/sum(p[i] for i in active)
        allowed = {i for i, l in enumerate(private) if l+offset > 0}
        if allowed == active:
            return q*offset, tuple(w*max(Q(0), l+offset)/ratio for w, l in zip(p, private))
        active = allowed


def reduced_probabilities(deficient, prices, q, last=None, exceptional=None):
    """Run the group scheduler. The exceptional group, when used, has index m-1."""
    m = len(prices)
    needed = m-q
    reduced = [Q(0)]*m

    def replay(order, probability):
        remaining = needed
        for i in order:
            if not remaining:
                reduced[i] += probability
            elif i not in deficient:
                remaining -= 1
        if remaining:
            raise AssertionError("missing sound group")

    def put_last(j, choice):
        if not choice:
            return
        others = tuple(i for i in range(m) if i != j)
        for order, mass in orders(tuple(prices[i] for i in others), needed):
            replay(tuple(others[i] for i in order)+(j,), choice*mass)

    if last is not None:
        for j, choice in enumerate(last):
            put_last(j, choice)
    else:
        j = m-1
        put_last(j, exceptional)
        # Seek the full quota in j before selecting this second order.
        for order, mass in orders(prices[:-1], needed-int(j not in deficient)):
            replay((j,)+order, (1-exceptional)*mass)
    return tuple(reduced)


def shadow_ratio(bases, prices):
    """Enumerate distinct one-deletion sets using no symmetric-sum identities."""
    shadow = {base-{v} for base in bases for v in base}

    def weight(family):
        return sum(1/prod((prices[v] for v in subset), start=Q(1)) for subset in family)

    return weight(shadow)/weight(bases)


class GroupChecks(unittest.TestCase):
    def test_static_orders(self):
        for costs in [(Q(4, 7),), (1, 5, 6, 3, 9), (1, 1, 1, 2, 2)]:
            costs = tuple(map(Q, costs))
            for t in range(len(costs)+1):
                self.assertEqual(sum(w for _, w in orders(costs, t)), 1)
                value = symmetric(costs, t+1)/symmetric(costs, t)
                for misses in combinations(range(len(costs)), len(costs)-t):
                    self.assertEqual(block_saving(costs, t, frozenset(misses)), value)

    def check_panel(self, blocks, k, q, exceptional=False):
        blocks = tuple(tuple(map(Q, block)) for block in blocks)
        m = len(blocks)
        h = [len(c)-r for c, r in zip(blocks, k)]
        private, a = [], []
        for c, r in zip(blocks, k):
            x = [1/v for v in c]
            private.append(symmetric(x, r-1)/symmetric(x, r))
            a.append(symmetric(x, r+1)/symmetric(x, r))
        group_prices = tuple(1/u for u in a)
        ratio = symmetric(a, q-1)/symmetric(a, q)
        p = [u*symmetric(a[:i]+a[i+1:], q-1)/symmetric(a, q) for i, u in enumerate(a)]
        delta = ratio-sum(z*l for z, l in zip(p, private))
        z, last = last_mix(p, private, ratio, q)
        self.assertEqual(sum(last), 1)
        self.assertTrue(all(w >= 0 for w in last))
        self.assertEqual(z == delta, all(l+delta/q >= 0 for l in private))
        theta = None
        lower = sum(private)+z
        if exceptional:
            self.assertEqual(len(set(private[:-1])), 1)
            r0 = symmetric(a[:-1], q-1)/symmetric(a[:-1], q)
            r1 = symmetric(a[:-1], q-2)/symmetric(a[:-1], q-1)
            d0 = r0-q*private[0]
            d1 = r1-(q-1)*private[0]-private[-1]
            self.assertEqual(delta, (1-p[-1])*d0+p[-1]*d1)
            theta = max(Q(0), (d0-d1)/(r0+group_prices[-1]))
            self.assertLessEqual(theta, 1)
            lower = sum(private)+min(d0, delta)
            last = None

        # Condition only on whether a group can supply its full quota.
        @cache
        def suffix(deficient):
            return reduced_probabilities(deficient, group_prices, q, last, theta)

        price = {(i, j): v for i, block in enumerate(blocks) for j, v in enumerate(block)}
        bases, restricted = set(), set()
        worst = sum(price.values())
        possibilities = [[frozenset(d) for size in range(r+2)
                          for d in combinations(range(len(block)), size)]
                         for block, r in zip(blocks, k)]
        for misses in product(*possibilities):
            deficient = frozenset(i for i in range(m) if len(misses[i]) > k[i])
            if len(deficient) > q:
                continue
            saving = Q(0)
            for i, prob in enumerate(suffix(deficient)):
                self.assertTrue(0 <= prob <= 1)
                saving += prob*block_saving(blocks[i], h[i]-1, misses[i])
                saving += (1-prob)*block_saving(blocks[i], h[i], misses[i])
            self.assertGreaterEqual(saving, lower)
            worst = min(worst, saving)
            if sum(map(len, misses)) == sum(k)+q:
                base = frozenset((i, j) for i, block in enumerate(misses) for j in block)
                bases.add(base)
                if m-1 not in deficient:
                    restricted.add(base)
                if lower == sum(private)+delta:
                    self.assertEqual(saving, lower)
        upper = shadow_ratio(bases, price)
        self.assertEqual(upper, sum(private)+delta)
        if exceptional:
            self.assertEqual(lower, min(upper, shadow_ratio(restricted, price)))
        if exceptional or lower == upper or q == 1:
            self.assertEqual(worst, lower)
        return lower, upper, theta

    def test_multiple_slots(self):
        blocks = [(3, 1, 5), (Q(1, 3), 4), (Q(2, 7), 5), (2, 1)]
        for q in (1, 2, 3):
            self.check_panel(blocks, [1, 0, 1, 1], q)
        # Equal private guarantees, unequal effective group prices.
        for q in (2, 3):
            lower, upper, _ = self.check_panel([(2, 2), (3, 3, 3), (Q(3, 2), 3), (6, Q(6, 5))],
                                               [1]*4, q)
            self.assertEqual(lower, upper)

    def test_heterogeneous_exception(self):
        for q in (1, 2, 3):
            self.check_panel([(2, 2), (3, 3, 3), (Q(3, 2), 3), (7, 8, 9)],
                             [1, 1, 1, 2], q, exceptional=True)

    def test_unbalanced_pair_examples(self):
        for n in (5, 6):
            args = ([(1, 1)]*n+[(2,)], [1]*n+[0], 2)
            lower, upper, _ = self.check_panel(*args)
            self.assertLess(lower, upper)
            actual = self.check_panel(*args, exceptional=True)
            expected = ((Q(37, 15), Q(37, 15), Q(1, 30)) if n == 5
                        else (Q(14, 5), Q(59, 21), Q(0)))
            self.assertEqual(actual, expected)


def bid_parameters(charge):
    low, high = .7, 1.
    for _ in range(60):
        b = (low+high)/2
        eta = (1-b*b)/2
        if charge*eta+eta*eta/2 > (1+2*b**3)/6:
            low = b
        else:
            high = b
    return b, eta, 1/(1-eta)


def survival(b, x):
    if x < (1-b*b)/2:
        return 1+b-sqrt(b*b+2*x)
    if x < b:
        return b+(1-b*b)/2-x
    return (1-x)*(b+(1-x)/2)


class BidChecks(unittest.TestCase):
    def test_rational_dual_and_tight_transitions(self):
        # Parametrize the curved survival segment by a rational second bid.
        for b in (Q(3, 4), Q(4, 5), Q(9, 10)):
            eta = (1-b*b)/2
            g = b+eta
            charge = ((1+2*b**3)/6-eta**2/2)/eta
            self.assertGreater(charge, 1)
            grid = {}
            tight = []
            for i in range(17):
                y = b+(1-b)*i/16
                x = (y*y-b*b)/2
                grid[x] = 1+b-y
                grid[y] = (1-y)*(b+(1-y)/2)
                z = eta+(b-eta)*i/16
                grid[z] = g-z
                tight.extend([(0, x), (x, y), (y, 1), (0, z), (z, 1)])

            def potential(x):
                x = Q(x)
                return g-x if x <= b else (1-x)*(b+(1-x)/2)

            self.assertEqual(grid[0], 1)
            self.assertEqual(grid[1], 0)
            for x, y in combinations(sorted(grid), 2):
                self.assertGreater(grid[x], grid[y])
                self.assertGreaterEqual(y*grid[x], potential(x)-potential(y))
            for x, y in tight:
                self.assertEqual(y*grid[x], potential(x)-potential(y))

    def test_primal_by_quadrature_and_dual_by_shortest_path(self):
        # Numerical replay on a regular mesh, independent of symbolic integration.
        count = 16000
        for h in (1, 1.25, 2, 10):
            b, eta, ratio = bid_parameters(h)
            if h == 1:
                self.assertAlmostEqual(ratio, 1.3363088553141702, places=12)
                self.assertGreater(ratio, 4/3)
            total = 0
            thresholds = [1e-8, .1, eta, .5, b, .92, 1]
            costs = [0.]*len(thresholds)
            for i in range(count):
                x = (i+.5)*b/count
                y = min(1., sqrt(b*b+2*x))
                mass = ratio*b/(count*y)
                total += mass
                for j, t in enumerate(thresholds):
                    costs[j] += mass*(h+x+(y if x < t else 0)+(1 if y < t else 0))
            self.assertAlmostEqual(total, 1, delta=1e-7)
            for cost, t in zip(costs, thresholds):
                self.assertAlmostEqual(cost/(h+t), ratio, delta=3/count)
            # Enumerate every increasing bid list implicitly by its final edge.
            grid = sorted({i/257 for i in range(258)} | {b, eta})
            optimum = [h]
            for j, y in enumerate(grid[1:], start=1):
                optimum.append(min(optimum[i]+y*survival(b, x)
                                   for i, x in enumerate(grid[:j])))
            self.assertAlmostEqual(optimum[-1], h+b+eta, places=12)

    def test_calendar_lower_bound_without_bid_extraction(self):
        b, eta, ratio = bid_parameters(1)
        for n in range(2, 8):
            # Dummy IDs are nonnegative. Truth IDs are negative.
            calendar = []
            counts = [0]
            first = [0]
            for j in range(1, n+1):
                size = n*min(j+1, n)
                calendar.extend(range(size))
                counts.extend([j-1]*size)
                calendar.append(-j)
                counts.append(j)
                first.append(len(calendar))
            horizon = len(calendar)
            calendar.extend(range(n*n))
            calendar.extend(-j for j in range(1, n+1))
            tail = [survival(b, j/n) for j in range(n+1)]
            # Any cut before detecting k pays for its distinct current columns.
            # Once k is seen, relax the remaining cost to just n^2 dummies.
            # Minimize over all cut sequences up to the reference first pass.
            best = [0]*(horizon+1)
            for a in reversed(range(horizon)):
                seen = set()
                best[a] = float('inf')
                for end in range(a+1, horizon+1):
                    seen.add(calendar[end-1])
                    bill = tail[counts[a]]*len(seen)
                    bill += n*n*(tail[counts[a]]-tail[counts[end]])
                    best[a] = min(best[a], bill+best[end])
            self.assertGreaterEqual(best[0]/(n*n)+1e-12, 1+b+eta)
            mean = 0.
            for k in range(1, n+1):
                second = horizon+n*n+k
                price = len(set(calendar[:first[k]]))+len(set(calendar[first[k]:second]))
                self.assertLessEqual(price, n*n+n*(k+3))
                mean += (tail[k-1]-tail[k])*price
            self.assertGreaterEqual(best[0]/mean, (1+b+eta)/((1+b+eta)/ratio+4/n))


if __name__ == "__main__":
    unittest.main()
