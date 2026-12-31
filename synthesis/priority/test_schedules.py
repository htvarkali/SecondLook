import itertools
import unittest
from fractions import Fraction

from schedules import PathCosts, controls, optimize, replay


class ScheduleTests(unittest.TestCase):
    def test_exhaustive(self):
        # All pairs of 4-check pass sequences including disappearing hits.
        for flags in itertools.product((False,True), repeat=8):
            data = [PathCosts(8,(2,3,6,1),(2,1,6,7),flags[:4]),
                    PathCosts(9,(1,3,2,5),(3,4,7,6),flags[4:])]
            candidates, strict = [], []
            for n in range(1,5):
                for ids in itertools.combinations(range(4), n):
                    r = replay(data,ids)
                    if r['hits']:
                        score = Fraction(r['total_ns'],r['hits']), n, ids
                        candidates.append(score)
                        if r['delayed']==r['lost']==0:
                            strict.append(score)
            fit = controls(data)
            self.assertEqual(fit['best_subset'], min(candidates)[2] if candidates else None)
            self.assertEqual(fit['preserve_first'], min(strict)[2] if strict else None)

    def test_lost_and_delayed(self):
        data = [PathCosts(3,(5,6,7),(10,11,12),flags)
                for flags in ((True,False,True),(True,False,False),(False,False,False))]
        self.assertEqual(replay(data,(2,)), dict(total_ns=99, hits=1, ms_per_hit=99/1e6,
                                                delayed=1,lost=1,total_delay_updates=32))
        self.assertEqual(optimize(data[2:]), None)
