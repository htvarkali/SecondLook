"""Independent small games for LENGTHS.md. No trained models or external inputs."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import comb
import unittest


def terminal(n, k):
    """Normalized terminal purchase cost and the minimizing decisions."""
    choices = {}

    @lru_cache(None)
    def value(r, j):
        if not j:
            return Q(0)
        stop = Q(comb(n, k), comb(n, k)-comb(n-r, k))
        if r == 1:
            choices[r, j] = True
            return stop
        step = j*value(r-1, j-1)
        if j < r:
            step += (r-j)*value(r-1, j)
        choices[r, j] = stop <= step/r
        return min(stop, step/r)

    return value(n, k), choices


def uniform_batch_value(n, k, price):
    """Independent full dynamic program over all possible next purchases."""
    @lru_cache(None)
    def adaptive(r, j):
        if not j:
            return Q(0)
        candidates = []
        for b in range(1, r+1):
            future = sum(comb(j, i)*comb(r-j, b-i)*adaptive(r-b, j-i)
                         for i in range(max(0, b-r+j), min(j, b)+1))
            candidates.append(price(n-r, n-r+b) + Q(future, comb(r, b)))
        return min(candidates)

    @lru_cache(None)
    def fixed(u):
        if u == n:
            return Q(0)
        survival = 1-Q(comb(u, k), comb(n, k))
        return min(price(u, v)*survival+fixed(v) for v in range(u+1, n+1))

    return fixed(0), adaptive(n, k)


def capped(n, k, d):
    sizes = [comb(k, a)*comb(n-k, a) for a in range(d+1)]
    return [Q(c, sum(sizes)) for c in sizes]


class LengthTests(unittest.TestCase):
    def test_explicit_values(self):
        self.assertEqual(terminal(12, 4)[0], Q(41603, 52360))
        for n in range(2, 51):
            self.assertEqual(terminal(n, 2)[0],
                             min(Q(r-1, 2*n-r-1)+Q(n-r, n-1) for r in range(2, n+1)))

    def test_arbitrary_edge_and_affine_prices(self):
        for n in range(1, 10):
            for k in range(1, n+1):
                alpha = terminal(n, k)[0]
                self.assertGreater(alpha, Q(632, 1000))
                for t in range(3):
                    def tariff(u, v):
                        if not t:
                            return Q(3, 5)+v-u
                        return Q(1+(u*67+v*23+t*11+13*u*v) % 41, 7)
                    fixed, adaptive = uniform_batch_value(n, k, tariff)
                    self.assertLessEqual(alpha*fixed, adaptive)
                    self.assertLessEqual(adaptive, fixed)
                    if not t:
                        self.assertGreater(5*adaptive, 4*fixed)

    def test_terminal_construction_and_extra_errors(self):
        epsilon = Q(1, 100000)
        for n in range(1, 9):
            for k in range(1, n+1):
                alpha, choices = terminal(n, k)

                def tariff(u, v):
                    return Q(comb(n, k), comb(n, k)-comb(u, k)) if v == n else epsilon

                fixed, adaptive = uniform_batch_value(n, k, tariff)
                self.assertEqual(fixed, 1)
                self.assertTrue(alpha <= adaptive <= alpha+n*epsilon)
                for m in range(k, n+1):
                    total = Q(0)
                    for errors in combinations(range(n), m):
                        j = k
                        for u in range(n):
                            if choices[n-u, j]:
                                total += tariff(u, n)
                                break
                            j -= u in errors
                            if j == 0:
                                break
                    mean = total/comb(n, m)
                    if m == k:
                        self.assertEqual(mean, alpha)
                    else:
                        self.assertLessEqual(mean, alpha)

    def test_irregular_menu(self):
        eps = Q(1, 10000)
        for m in range(2, 7):
            k = 2*m+1
            n = k+m
            for d in range(1, m+1):
                law = capped(n, k, d)
                high = m/sum(a*p for a, p in enumerate(law))

                def price(b):
                    if b in (m, k-1):
                        return eps
                    return high if b < m else Q(1)

                # Check the prior lower bound independently with a shortest
                # path using the best possible survival at every origin.
                bills = [Q(0)]
                for v in range(1, n+1):
                    candidates = []
                    for u in range(v):
                        s = Q(1)
                        if u >= k:
                            s -= sum(p*Q(comb(u-k, a), comb(m, a))
                                     for a, p in enumerate(law))
                        candidates.append(bills[u]+price(v-u)*s)
                    bills.append(min(candidates))
                self.assertEqual(bills[-1], 1)

                # Count reserved corrections and outside errors on every
                # admissible orbit, including all surplus-error counts.
                limit = 2*eps+Q(d, m)+Q(d*d, k)*(high-1)
                for a in range(d+1):
                    for b in range(a, m+1):
                        expected = Q(0)
                        for x in range(a+1):
                            probability = Q(comb(m, x)*comb(k-m, a-x), comb(k, a))
                            for y, mass in ((0, Q(m-b, m)), (1, Q(b, m))):
                                initial = k-m-(a-x)+b-y
                                if initial+m < k:
                                    cost = eps+1
                                else:
                                    cost = 2*eps+(high if initial+m-x < k else 0)
                                expected += probability*mass*cost
                        self.assertLessEqual(expected, limit)
        self.assertLess(2*eps+Q(1, 10)+Q(9, 1001)+Q(1, 1001**2), Q(1, 9))

    def test_affine_prior_and_envelopes(self):
        # Exercise integer rounding and both sides of the price transitions.
        for k in range(2, 9):
            for outside in range(2, 10):
                n = k+outside
                for d in range(2, min(3, k, outside)+1):
                    b = 0 if k == d else k
                    m = n-b
                    c = Q(d*(m+1), d+1)
                    rho = Q(d, k+1) if b else Q(0)
                    law = capped(n, k, d)
                    f = [Q(0)]*k + [sum(p*Q(comb(t, a), comb(outside, a))
                                         for a, p in enumerate(law))
                                    for t in range(outside+1)]
                    for s, v in enumerate(f):
                        self.assertLessEqual(v, Q(s, n)**d)
                    mean = sum(1-v for v in f[:-1])
                    self.assertGreaterEqual(mean, b+c-rho)
                    prefix = [Q(0)]
                    for v in f[:-1]:
                        prefix.append(prefix[-1]+v)
                    for launch in [Q(0), Q(m, 48), Q(m, 4), Q(m, 3), Q(m)]:
                        h = min(prefix[s]+launch*(1-f[s]) for s in range(1, n+1))
                        lower = launch-Q(d**d, (d+1)*n**d)*(launch+Q(b+d, d+1))**(d+1)
                        self.assertGreaterEqual(h, lower)
                        benchmark = b+c-rho+launch+h
                        fixed = min(n+launch, min(
                            n+2*launch-(m-x+launch)*Q(comb(x, d), comb(m, d))
                            for x in range(1, m)))
                        # A phase-shifted partition is also feasible.
                        fixed = min(fixed, min(
                            b+c+launch+Q(l-1, 2)+launch*(c-1)/l
                            for l in range(1, n+1)))
                        self.assertGreater(5*benchmark, 4*fixed)


if __name__ == '__main__':
    unittest.main()
