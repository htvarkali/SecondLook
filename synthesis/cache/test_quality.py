"""Independent small-panel checks of the net-value and rank-capture bounds."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
import unittest

from quality import ALPHA, campaign, example, power, robust_credit, uniform_floor


class QualityTests(unittest.TestCase):
    def test_incomplete_graph_or_strata(self):
        edges = {(0, 1): 1, (1, 2): 1, (0, 2): 100}
        self.assertEqual(uniform_floor(edges, {1: F(0)}), 2)
        self.assertEqual(uniform_floor({(0, 2): 100}, {}), 100)
        for prices, caps in [
            (edges, {}), ({}, {}), (edges, {0: ALPHA}), (edges, {2: ALPHA}),
            ({(0, 2): 100, (0, 1): 1}, {1: ALPHA}),
            ({(0, 2): 100, (0, 1): 1, (2, 1): 1}, {1: ALPHA}),
        ]:
            with self.assertRaises(ValueError):
                uniform_floor(prices, caps)
        for weights in ({}, {1: 1}, {0: 1, 1: 1}):
            with self.assertRaises(ValueError):
                robust_credit({0: {0: 0}}, weights, 0)

    def test_randomized_power(self):
        # Enumerate all placements, then solve the fractional knapsack problem.
        for n in range(2, 9):
            for seen in range(1, n):
                laws = []
                for k in range(n+1):
                    counts = [0]*(seen+1)
                    for subset in combinations(range(n), k):
                        counts[sum(i < seen for i in subset)] += 1
                    laws.append([F(v,comb(n,k)) for v in counts])
                for e in range(n):
                    for k in range(e+1,n+1):
                        benefit, budget = F(0), ALPHA
                        pairs = zip(laws[e],laws[k])
                        for p,q in sorted(pairs,key=lambda a:a[1]/a[0] if a[0] else n**n,
                                          reverse=True):
                            take = min(F(1),budget/p) if p else F(1)
                            benefit += q*take
                            budget -= p*take
                        self.assertEqual(power(n,e,k,seen),benefit)
                        self.assertLessEqual(power(n,e,k,seen,randomized=False),benefit)

    def test_discounted_bulk_costs(self):
        # Competing prices need not be monotone or subadditive. Enumerate all
        # paths through a four-item graph and all feasible half-mass allocations.
        for prices in product((1,3,7),repeat=4):
            edges={(u,v):F(prices[v-u-1]) for v in range(1,5) for u in range(v)}
            caps={1:F(0),2:F(1,2),3:F(1)}
            lower=uniform_floor(edges,caps)
            exact=edges[0,4]
            for first in range(1,4):
                cost={}
                for end in range(first,5):
                    mid=range(first+1,end)
                    paths=[(0,first)+internal+((end,) if end>first else ())
                           for l in range(len(mid)+1) for internal in combinations(mid,l)]
                    cost[end]=min(sum(edges[u,v] for u,v in zip(path,path[1:]))
                                  for path in paths)
                for stops in product(cost,repeat=2):
                    if all(sum(t<=j for t in stops)<=2*p for j,p in caps.items()):
                        exact=min(exact,sum(cost[t] for t in stops)/2)
            self.assertEqual(exact,lower)

    def test_capture_dual(self):
        # A nonmonotone deterministic score can attain the minimum strictly
        # above the capture floor. Compare the primal hull to the dual formula.
        curves={0:{0:4,1:0,2:3,3:2},1:{1:0,2:6,3:5}}
        weights={0:F(3,2),1:F(1,2)}
        slopes={F(0)}
        for curve in curves.values():
            for x,y in combinations(curve,2):
                slopes.add(max(F(0),F(curve[y]-curve[x],y-x)))
        for c in range(25):
            m=F(c,4)
            dual=max(s*m+sum(weights[k]*min(v-s*j for j,v in curve.items())
                           for k,curve in curves.items()) for s in slopes)
            self.assertEqual(robust_credit(curves,weights,m),dual)
        with self.assertRaises(ValueError):
            robust_credit(curves,weights,F(25,4))

    def test_campaign(self):
        values=example()
        self.assertEqual(values["credit"],F(32072,609))
        expected = 19*(power(30,0,2,12,randomized=False)
                       +power(30,1,3,12,randomized=False)
                       +2*power(30,0,4,12,randomized=False))
        self.assertEqual(expected,values["credit"])
        cutoff = 5+510*(1-F(97,100)*(1-ALPHA))
        self.assertLess(21*values["margin"],cutoff)
        self.assertGreater(22*values["margin"],cutoff)
        self.assertLess((515+22*values["ranked"])/(2+22*(1-ALPHA)),
                        F(97,100)*(510+22*values["uniform"])/24)


    def test_eight_start_campaign(self):
        curves = {k:{c:19*power(30,10-c,k-c,12,randomized=False) for c in range(11)}
                  for k in (12,14)}
        credit = robust_credit(curves,{12:F(2),14:F(2)},F(198,5))
        self.assertEqual(credit,F(122018,2175))
        beta = F(97,100)*(1-ALPHA)
        floor = example()["uniform"]
        self.assertLessEqual(5*(beta*floor-260+credit),5+510*(1-beta))
        self.assertGreater(6*(beta*floor-260+credit),5+510*(1-beta))
        self.assertLess((515+6*(260-credit))/(2+6*(1-ALPHA)), F("218.942"))
        self.assertGreater((510+6*floor)/8,F("226.601"))

    def test_zero_miss_supporting_line(self):
        # A pass can never exceed ten errors. On failures, derive the zero-risk
        # credits directly by counting samples, independently of power().
        for k in range(11):
            for c in range(k+1):
                self.assertEqual(power(30, 10-c, k-c, 12, alpha=0), 0)
        slope = F(5814, 1015)
        for k, contacts in [(12, {9, 10}), (14, {10})]:
            top = {12: F(1786, 145), 14: F(10279, 609)}[k]
            for c in range(11):
                count = sum(comb(k-c, x)*comb(30-k+c, 12-x)
                            for x in range(11-c, 13))
                safe = F(19*count, comb(30, 12))
                ordinary = 19*power(30, 10-c, k-c, 12, randomized=False)
                line = top - slope*(10-c)
                self.assertGreaterEqual(ordinary, safe)
                self.assertGreaterEqual(safe, line)
                self.assertEqual(safe == line, c in contacts)
                if c in contacts:
                    self.assertEqual(ordinary, safe)

    def test_zero_miss_repayment(self):
        for capture, starts in [(39, 7), (F(198, 5), 4)]:
            baseline = example(capture)
            safe = example(capture, ranked_alpha=0)
            self.assertEqual(safe["uniform"], baseline["uniform"])
            self.assertEqual(safe["credit"], baseline["credit"])
            self.assertEqual(safe["credit"], F(177802, 3045)-F(5814, 1015)*(40-capture))
            cutoff = 515 - F(97, 100)*510
            self.assertLessEqual((starts-1)*safe["margin"], cutoff)
            self.assertGreater(starts*safe["margin"], cutoff)
            observed, upper, lower = campaign(capture, ranked_alpha=0)
            self.assertEqual(observed, starts)
            self.assertEqual(upper, (515+starts*safe["ranked"])/(2+starts))
            self.assertEqual(lower, (510+starts*baseline["uniform"])/(2+starts))
            self.assertLess(upper, F(97, 100)*lower)
        with self.assertRaises(ValueError):
            campaign(0, ranked_alpha=0)


if __name__ == "__main__":
    unittest.main()
