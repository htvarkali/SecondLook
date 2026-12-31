import itertools
import unittest
from fractions import Fraction as F

import minimax as m


class MinimaxTests(unittest.TestCase):
    def test_ordered_likelihoods(self):
        for s in range(m.D+1):
            outcomes = list(itertools.combinations(range(m.D), s))
            for j in range(m.D+1):
                for prefix in itertools.product((0, 1), repeat=j):
                    hits = sum(all(int(i in row) == bit for i,bit in enumerate(prefix))
                               for row in outcomes)
                    self.assertEqual(m.word(m.D, s, j, sum(prefix)), F(hits, len(outcomes)))

    def test_pass_and_placement_extremes(self):
        for c in (0, 1):
            for k in range(c, m.E+1):
                for rule in (m.single, m.controller):
                    _, risk = rule(k, c)
                    self.assertEqual(risk, m.RISK if k == 2 else 0)
        self.assertEqual(m.upper(m.controller), F("10.88325"))
        self.assertEqual(m.upper(m.single), F("11.048125"))
        self.assertEqual(m.upper(lambda k,c:m.controller(k,c,(0,0)), ratio=True),F("10.9625"))

    def test_saddles(self):
        values = m.certify()
        self.assertEqual(values["adaptive"],(F("10.88325"),F("11.048125"),F("12.2")))
        self.assertEqual(values["one"],(F("11.590125"),F("11.048125"),F("12.2")))
        self.assertGreaterEqual(values["ratio_lower"],F("10.9520511523"))
        self.assertLessEqual(values["ratio_lower"],values["ratio_upper"])
        self.assertLess(values["ratio_upper"], F("10.952051153"))
        self.assertGreater(m.residual(values["ratio_lower"]),0)
        self.assertLess(m.residual(values["ratio_upper"]),0)
        self.assertLess(values["ratio_upper"]-values["ratio_lower"], F(1,10**14))
        self.assertLess(values["ratio_upper"], min(values["one"]))

    def test_single_ratio(self):
        law = m.law(pass_group=F(1,2))
        residuals = tuple(m.lower(i,law,one=True,target=F("11.0875")) for i in m.GRID)
        self.assertEqual(residuals,(F(879,1600),F(0),F(89,80)))
        self.assertEqual(m.certify()["one_look_ratio"], F("11.0875"))

    def test_small_cap(self):
        with self.assertRaises(ValueError):
            m.lower(3,m.law(),multipliers=(0,-1))
        with self.assertRaises(ValueError):
            m.law(failure_group=F(1,2))
        with self.assertRaises(ValueError):
            m.upper(lambda k,c:m.controller(k,c,(0,F(1,50))))


if __name__ == "__main__":
    unittest.main()
