"""Small exhaustive checks for stable witnesses and the tariff objective."""
import unittest
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

import numpy as np

from partition import optimize, promote


def exhaustive(ranks, prices):
    """Charge the actual chunks on every path, without a reach recurrence."""
    n = max(prices)
    options = sorted(prices)[:-1]
    candidates = []
    for size in range(len(options)+1):
        for cuts in combinations(options, size):
            total = 0
            for rank in ranks:
                u = 0
                for v in cuts + (n,):
                    total += prices[v-u]
                    if v >= rank:
                        break
                    u = v
            candidates.append((total, size, cuts))
    total, _, cuts = min(candidates)
    return dict(lengths=list(cuts), mean_ns=total/len(ranks))


def mean_rank(size, positives, needed):
    """Average rank over equiprobable placements, using one-based positions."""
    if not needed:
        return F(0)
    places = combinations(range(1,size+1), positives)
    return F(sum(x[needed-1] for x in places), comb(size, positives))


class PartitionTests(unittest.TestCase):
    def test_stability_at_every_overshoot(self):
        for n in range(1,7):
            ids = np.arange(n)[::-1]
            for bits in product((0,1), repeat=n):
                failed = [j for j,x in zip(ids,bits) if x]
                for k in range(1,len(failed)+1):
                    first = failed[:k]
                    rest = [j for j in ids if j not in first]
                    for end in range(list(ids).index(first[-1])+1, n+1):
                        got = promote(ids, bits[:end], k-1)
                        self.assertEqual(got.tolist(),first+rest)
            self.assertEqual(ids.tolist(),list(reversed(range(n))))

    def test_window_and_path_invariance(self):
        n, k = 4, 2
        failed = [set(c) for r in range(k,n+1) for c in combinations(range(n),r)]
        for trajectory in product(failed, repeat=3):
            order = np.array([2,0,3,1])
            initial = order.tolist()
            history = []
            for current in trajectory:
                bits = np.array([j in current for j in order])
                rank = int(np.flatnonzero(bits)[k-1])+1
                for w in range(1,len(history)+1):
                    sets = history[-w:]
                    union = set.union(*sets)
                    self.assertEqual(union,set(order[:len(union)]))
                    self.assertEqual(rank<=len(union),len(union & current)>=k)
                    self.assertLessEqual(len(union),k+sum(len(b-a) for a,b in zip(sets,sets[1:])))
                after = promote(order,bits[:rank],k-1)
                self.assertEqual(after.tolist(),promote(order,bits,k-1).tolist())
                history.append(set(after[:k]))
                expected = sorted(initial, key=lambda i:tuple(i not in w for w in reversed(history)))
                self.assertEqual(after.tolist(),expected)
                order = after

    def test_optimize_every_grid_subset(self):
        rng = np.random.default_rng(1007)
        for step in (1,2,5,1024):
            for count in range(1,8):
                for _ in range(6):
                    prices = {j*step:int(rng.integers(0,100)) for j in range(1,count+1)}
                    ranks = rng.integers(1,max(prices)+1,size=25).tolist()
                    self.assertEqual(optimize(ranks,prices),exhaustive(ranks,prices))
        # Check all 2,048 partitions in the twelve-batch case.
        prices = {n: n + 970 for n in range(1024,12289,1024)}
        ranks = [1,1024,1025,2500,4000,5100,9381,12288]
        self.assertEqual(optimize(ranks,prices),exhaustive(ranks,prices))

    def test_ties_and_pass(self):
        self.assertEqual(optimize([3],{1:1,2:2,3:3})["lengths"],[])
        self.assertEqual(optimize([3],{1:2,2:3,3:6})["lengths"],[1])
        self.assertEqual(optimize([1,4],{2:0.,4:0.})["lengths"],[])
        self.assertEqual(optimize([2,4],{2:0.25,4:0.75})["mean_ns"],0.375)

    def test_repair_bound(self):
        for n in range(1,10):
            for k in range(1,n+1):
                for d in range(min(k,n-k)+1):
                    worst = max(k+mean_rank(n-k,m,lost)
                                for lost in range(d+1) for m in range(lost,n-k+1))
                    upper = k+F(d*(n-k+1),d+1)
                    lower = mean_rank(k,k-d,k-d)+mean_rank(n-k,d,d)
                    self.assertEqual(worst,upper)
                    self.assertEqual(upper-lower,F(d,k-d+1))

    def test_invalid(self):
        for ranks, prices in (([0],{2:1}),([1],{}),([],{2:1}),([1.1],{2:1}),
                              ([1],{1:-2}),([1],{1:np.nan}),([1],{1:1,3:1})):
            with self.assertRaises(ValueError):
                optimize(ranks,prices)
        for bits, e in (([1,0],1),([1,1],-1),([0,2],0),([1,1,0],0),([],0)):
            with self.assertRaises(ValueError):
                promote([1,0],bits,e)


if __name__=="__main__":
    unittest.main()
