"""Independent exact checks of search costs, couplings and layer counts."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations
from math import prod
import unittest


def subsets(elements, size):
    return [frozenset(items) for items in combinations(elements, size)]


def product_law(layer, costs):
    masses = {s: 1 / prod((costs[i] for i in s), start=Q(1)) for s in layer}
    total = sum(masses.values())
    return {s: w / total for s, w in masses.items()}, total


def lower_shadow(family):
    return {b - {i} for b in family for i in b}


def hierarchical_policy(elements, bases, costs):
    """Replay the adaptive policy, tracking each location left uninspected."""
    @cache
    def recurse(active, choices):
        rank = len(next(iter(choices)))
        if rank == len(active):  # The remaining locations can be left uninspected.
            return {active: dict.fromkeys(active, Q(1))}
        if rank == 0:
            return {frozenset(): {}}
        prob, _ = product_law(choices, costs)
        prev, _ = product_law(lower_shadow(choices), costs)
        # Linearity allows us to track the probability of leaving each item.
        result = {b: dict.fromkeys(b, Q(0)) for b in choices}
        mass = {}
        for i in sorted(active):
            p = sum(w for b, w in prob.items() if i in b)
            s = sum(w for d, w in prev.items() if i in d)
            if p < s:
                raise ValueError("Inclusion probability decreased")
            if p == 0 or p == 1 or p == s:
                mass = {i: Q(1)}
                break
            mass[i] = p * (1-p) / (p-s)

        for i, weight in mass.items():
            fraction = weight / sum(mass.values())
            always_miss = all(i in b for b in choices)
            for response in (False, True):
                branch = frozenset(b - {i} for b in choices if (i in b) == response)
                if not branch:
                    continue
                subtree = recurse(active - {i}, branch)
                for rest, unseen in subtree.items():
                    b = rest | {i} if response else rest
                    if always_miss:
                        result[b][i] += fraction
                    for j in rest:
                        result[b][j] += fraction * unseen[j]
        return result

    return recurse(elements, bases)


def transversal_bases(m, b, free=False):
    """Match representatives to each private slot and the leftover shared slot."""
    e = m*b
    slots = [range(j*b, (j+1)*b) for j in range(m)] + [range(e+1)]
    if free:
        slots = [(*slot, e+1) for slot in slots]
    family = {frozenset()}
    for slot in slots:
        family = {s | {i} for s in family for i in slot if i not in s}
    return family


def group_cost(m, b, price, last_probability):
    """Worst expected bill over all feasible placements, including surplus hits.

    Isomorphic placements share the sorted list of miss counts. Sample each
    location without replacement, continuing until the actual hit threshold.
    """
    @cache
    def draw(groups, need, remaining=0, misses=0, quota=0):
        if not need:
            return Q(0)
        if not remaining or not quota:
            if not groups:
                # Only the postponed special probe can remain in this state.
                if need != 1:
                    raise AssertionError("The grouped policy missed a required hit")
                return price
            return sum(draw(groups[:j]+groups[j+1:], need, b, count, b-1)
                       for j, count in enumerate(groups)) / len(groups)
        cost = Q(1)
        if misses:
            cost += Q(misses, remaining)*draw(groups, need, remaining-1, misses-1, quota)
        if remaining > misses:
            cost += Q(remaining-misses, remaining)*draw(
                groups, need-1, remaining-1, misses, quota-1)
        return cost

    worst = Q(0)
    for special_hit in (0, 1):
        for groups in combinations_with_replacement(range(3), m):
            if groups.count(2) > special_hit:
                continue
            first = price + draw(groups, m*(b-1)-special_hit)
            last = draw(groups, m*(b-1))
            bill = (1-last_probability)*first + last_probability*last
            worst = max(worst, bill)
    return worst


def shared_policy(groups, capacity, costs):
    """Compute the active groups by scanning breakpoints of the scalar equation."""
    ell, a = [], []
    for group, k in zip(groups, capacity):
        # Coefficients of the product of (1 + z / price) in this group.
        coeff = [Q(1)] + [Q(0)]*len(group)
        for i in group:
            for j in range(k+1, 0, -1):
                coeff[j] += coeff[j-1]/costs[i]
        ell.append(coeff[k-1]/coeff[k] if k else Q(0))
        a.append(coeff[k+1]/coeff[k])
    slope, intercept = Q(0), Q(0)
    for i in sorted(range(len(groups)), key=ell.__getitem__, reverse=True):
        if slope and 1-intercept <= -ell[i]*slope:
            break
        slope += a[i]
        intercept += a[i]*ell[i]
    delta = (1-intercept)/slope
    last = [v*max(Q(0), delta+w) for v, w in zip(a, ell)]
    return sum(ell)+delta, last


def shared_replay(groups, capacity, costs, last):
    """Evaluate the actual known-count search orders without using saving ratios."""
    @cache
    def local(group, misses, quota):
        if not quota:
            return Q(0)
        total, bill = Q(0), Q(0)
        for block in subsets(group, quota):
            mass = prod(costs[i] for i in block)
            for suffix in permutations(group-block):
                # Every initial block has the same number of suffix permutations.
                total += mass
                remaining = quota
                for item in (*sorted(block), *suffix):
                    bill += mass*costs[item]
                    remaining -= item not in misses
                    if remaining == 0:
                        break
        return bill/total

    def replay(misses):
        expected = Q(0)
        for final, probability in enumerate(last):
            if not probability:
                continue
            order = [i for i in range(len(groups)) if i != final] + [final]
            need = len(costs)-sum(capacity)-1
            for i in order:
                group = groups[i]
                quota = min(need, len(group)-capacity[i])
                expected += probability*local(group, misses & group, quota)
                need -= min(quota, len(group-misses))
                if not need:
                    break
            if need:
                raise AssertionError('Policy did not certify the placement')
        return expected

    return replay


class MatroidChecks(unittest.TestCase):
    def check_paving(self, costs, rank, excluded):
        elements = frozenset(range(len(costs)))
        bases = frozenset(b for b in subsets(elements, rank)
                          if not any(b <= flat for flat in excluded))
        previous = lower_shadow(bases)
        self.assertEqual(previous, set(subsets(elements, rank-1)))
        # Directly check basis exchange so the example really is a matroid.
        for b in bases:
            for a in bases:
                for i in b-a:
                    self.assertTrue(any((b-{i}) | {j} in bases for j in a-b))
        # Check each coefficient, represented by the union and intersection.
        for i in elements:
            difference = Counter()
            for b in bases:
                for d in previous:
                    difference[b | d, b & d] += (i in b) - (i in d)
            self.assertGreaterEqual(min(difference.values()), 0)
            for b in bases:
                if i in b:
                    self.assertEqual(difference[b, b-{i}], 1)
        prob, mass = product_law(bases, costs)
        prev, small_mass = product_law(previous, costs)
        unseen = hierarchical_policy(elements, bases, costs)
        rows = Counter()
        for b, rates in unseen.items():
            self.assertEqual(sum(costs[i]*rates[i] for i in b), small_mass/mass)
            for i in b:
                rows[b - {i}] += prob[b]*mass*costs[i]*rates[i]/small_mass
        self.assertEqual(dict(rows), prev)

    def test_paving_coefficients_and_policy_coupling(self):
        # Lines of the binary projective plane, with intersecting miss caps.
        lines = [frozenset((i, j, k)) for i, j, k in combinations(range(7), 3)
                 if (i+1) ^ (j+1) ^ (k+1) == 0]
        self.assertEqual(len(lines), 7)
        self.check_paving((Q(1, 7), 9, 4, 3, 8, 6, 2), 3, lines)
        # A non-sparse paving example, and a coloop in a separate example.
        self.check_paving((1, 3, 8, 7, 2, 6), 3, [{0, 1, 2, 3}, {0, 4, 5}])
        self.check_paving((2, 4, 5, 7), 3, [{0, 1, 2}])
        self.check_paving((Q(1, 5), 3, 8), 1, [{0}])

    def test_free_extension_counterexample(self):
        family = transversal_bases(5, 2)
        prior = lower_shadow(family)
        self.assertEqual((len(family), len(prior)), (112, 272))
        # A new element occupying any open slot gives the free extension.
        with_free = transversal_bases(5, 2, free=True) - family
        self.assertEqual(with_free, {d | {11} for d in prior})
        self.assertEqual(Q(sum(10 in s for s in family), len(family)), Q(2, 7))
        self.assertEqual(Q(sum(10 in s for s in with_free), len(with_free)), Q(5, 17))
        self.assertEqual(Q(11) - Q(len(prior), len(family)), Q(60, 7))
        self.assertEqual(group_cost(5, 2, Q(1), Q(0)), Q(43, 5))

    def check_shared(self, blocks, capacity):
        costs = tuple(Q(c) for block in blocks for c in block)
        groups = []
        start = 0
        for block in blocks:
            groups.append(frozenset(range(start, start+len(block))))
            start += len(block)
        saving, last = shared_policy(groups, capacity, costs)
        self.assertEqual(sum(last), 1)
        self.assertGreaterEqual(min(last), 0)
        replay = shared_replay(groups, capacity, costs, last)
        rank = sum(capacity)+1
        bases = {}
        worst = Q(0)
        for j in range(rank+1):
            for d in subsets(range(len(costs)), j):
                excess = [max(0, len(d & g)-k) for g, k in zip(groups, capacity)]
                if sum(excess) > 1:
                    continue
                bill = replay(d)
                self.assertLessEqual(bill, sum(costs)-saving)
                worst = max(worst, bill)
                if j == rank:
                    bases[d] = excess.index(1)
                    if last[bases[d]] > 0:
                        self.assertEqual(bill, sum(costs)-saving)
        self.assertEqual(worst, sum(costs)-saving)
        # Independent dual bound. Enumerate every nonempty choice of groups,
        # weighing distinct sets only once regardless of the number of deletions.
        bounds = {}
        for size in range(1, len(groups)+1):
            for selected in subsets(range(len(groups)), size):
                family = {b for b, i in bases.items() if i in selected}
                bounds[selected] = (product_law(lower_shadow(family), costs)[1]
                                    / product_law(family, costs)[1])
        active = frozenset(i for i, p in enumerate(last) if p)
        self.assertEqual(saving, min(bounds.values()))
        self.assertEqual(saving, bounds[active])
        return last, bounds[frozenset(range(len(groups)))]-saving

    def test_shared_slot_with_heterogeneous_groups(self):
        self.check_shared([(2, 5, Q(1, 3))], [2])  # Zero required hits.
        self.check_shared([(3,), (Q(1, 5), 17)], [0, 0])
        self.check_shared([(1, 4), (Q(9, 5), 6), (Q(2, 3), 9, 11)], [0, 1, 2])
        self.check_shared([(7, 1, 2, 3), (5, Q(4, 7), 9), (19,)], [2, 1, 0])
        # A zero-probability final group at the boundary still allows equality.
        last, gap = self.check_shared([(1, 1)]*4 + [(Q(7, 3),)], [1]*4+[0])
        self.assertEqual(last[-1], 0)
        self.assertEqual(gap, 0)
        # A group with a positive private capacity can be excluded strictly.
        last, gap = self.check_shared([(1, 1, 1), (1, 1, 1), (1, 1, 1, 1),
                                       (Q(1, 100), Q(1, 50))], [1, 1, 2, 1])
        self.assertEqual(last[-1], 0)
        self.assertGreater(gap, 0)

    def test_transversal_minimax(self):
        # Compare an explicit policy upper bound with independent lower bounds
        # from exact placements, using both the full and restricted priors.
        for m, b in [(1, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 2), (5, 2), (6, 2)]:
            family = transversal_bases(m, b)
            restricted = {s for s in family if m*b not in s}
            for price in (Q(1, 4), Q(1), Q(13, 2)):
                with self.subTest(groups=m, group_size=b, price=price):
                    costs = [Q(1)]*(m*b) + [price]

                    def shadow_bound(choices):
                        return (product_law(lower_shadow(choices), costs)[1]
                                / product_law(choices, costs)[1])

                    h, restricted_bound = shadow_bound(family), shadow_bound(restricted)
                    a = Q(m*(b-1), 2)
                    left = Q(m, b)
                    right = Q(m-1, b) + 1/a
                    self.assertEqual(h, (left+a*price*right)/(1+a*price))
                    self.assertEqual(restricted_bound, right)
                    self.assertEqual(h > right, m*(b-1) > 2*b)
                    last = max(Q(0), (right-left)/(price+1/a))
                    self.assertEqual(group_cost(m, b, price, last),
                                     sum(costs) - min(h, restricted_bound))


if __name__ == '__main__':
    unittest.main()
