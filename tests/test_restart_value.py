"""Accounting and tuning checks for src/restart_value.py. Run: python3 -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import restart_value as rv

def one(H, p, steps, curv=1, c=2000, q=.5):
    cost, ok = rv.attempts(np.array([p]), np.array([H]), [q], [c], steps, curv)
    return int(cost[0, 0, 0]), bool(ok[0, 0, 0])

class Accounting(unittest.TestCase):
    def test_hit_before_checkpoint_beats_warning(self):
        self.assertEqual(one(850, 1., [1000]), (850, True))
    def test_hit_at_checkpoint_beats_warning(self):
        self.assertEqual(one(100, 1., [100]), (100, True))
    def test_only_reached_diagnostics_are_charged(self):
        steps = list(range(0, 101, 10))
        self.assertEqual(one(35, 1., steps), (35 + 4*rv.HESS, True))
        self.assertEqual(one(100, 1., steps), (100 + 10*rv.HESS, True))
    def test_warning_after_checkpoint(self):
        self.assertEqual(one(101, 1., [100]), (100 + rv.HESS, False))
    def test_no_warning_runs_to_hit_or_cutoff(self):
        self.assertEqual(one(1500, 0., [100]), (1500 + rv.HESS, True))
        self.assertEqual(one(rv.NEVER, 0., [100], curv=0), (2000, False))

class Tuning(unittest.TestCase):
    def test_pricing_half_cannot_change_the_choice(self):
        rng = np.random.default_rng(0); p = rng.random(200); H = rng.integers(200, 9000, 200)
        a, b = np.arange(100), np.arange(100, 200)
        first = rv.choose(p, H, [100], 1, a)
        p2, H2 = p.copy(), H.copy(); p2[b] = p2[b]**4; H2[b] = 5000
        self.assertEqual(first, rv.choose(p2, H2, [100], 1, a))

if __name__ == "__main__": unittest.main()
