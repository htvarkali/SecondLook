"""Finite checks of pathwise quota irrelevance and its boundary."""
from fractions import Fraction
from itertools import product
import unittest

import numpy as np
from exposure import coupled
from repair_gap import worst_case


class ExposureTests(unittest.TestCase):
    def test_matched_groups(self):
        checked = 0
        for n in range(2,7):
            for k in range(1,n):
                for b in product((0,1),repeat=n):
                    for j in range(min(n-k,k)+1):
                        for block in (1,2,3):
                            row,_,_ = coupled(np.arange(k),np.array(b),j,62,block)
                            if row["pass_now"] or row["prefetch"] < row["lost"]:
                                self.assertTrue(row["same"])
                                checked += 1
        self.assertGreater(checked,500)

    def test_overshoot_can_matter(self):
        # Seeing enough outside errors can make a later old chunk unnecessary.
        bits = np.array([1,1,1,1])
        row,base,quota = coupled(np.arange(2),bits,2,71,1)
        self.assertFalse(row["same"])
        self.assertNotEqual(set(base[1]),set(quota[1]))

    def test_zero_gap_and_known_case(self):
        self.assertEqual(worst_case(3,5,0),(3,3))
        self.assertEqual(worst_case(2,4,1),(Fraction(7,2),Fraction(16,5)))
