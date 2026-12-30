"""Synthetic full paths only. The brute-force oracle never uses the transform."""
import csv
from fractions import Fraction
import io
import unittest

from .envelope import FULL, GRID, _mask, _price, schedule_totals, produce


def fixture(seed, *hits):
    return dict(task="toy", seed=seed, steps=80, target=300, hit=min(hits, default=None),
                checks=[[t,300 if t in hits else 299] for t in GRID])


def brute(rows, mask):
    steps = [0]+[t for j,t in enumerate(GRID[1:-1]) if mask & (1 << j)]+[80]
    updates = checks = solves = errors = 0
    for row in rows:
        hit = None
        for t in steps:
            checks += 1
            if row["checks"][t//5][1] >= row["target"]:
                hit = t
                break
        solves += int(hit is not None)
        updates += t
        errors += int(hit != row["hit"])
    return updates, checks, solves, errors


class EnvelopeTests(unittest.TestCase):
    def test_every_mask(self):
        rows = [fixture(0), fixture(1,0), fixture(2,5), fixture(3,5,75),
                fixture(4,35,45,80), fixture(5,80), fixture(6,75)]
        totals = schedule_totals(rows)
        for i, observed in enumerate(totals):
            self.assertEqual(observed, brute(rows,i))
        price = Fraction(1,4)
        values = [(Fraction(4*u+c,4*h),i) for i,(u,c,h,d) in enumerate(totals)]
        output = _price("toy", totals, {"End":0}, "0.25", price)
        self.assertEqual(output[-2]["mask"], min(values)[1])
        self.assertEqual(output[-1]["mask"], min(v for v in values if totals[v[1]][3]==0)[1])
        self.assertEqual((output[0]["missed"],output[0]["delayed"]), (3,1))
        self.assertIsNone(output[0]["constrained_regret_pct"])

    def test_conditional_tolerance_and_frontier(self):
        # Exactly one delayed detection in 20 hits. End is eligible and is
        # cheaper at high check prices. Dense has no errors but is dominated.
        rows = [fixture(0,5,80)]+[fixture(i,80) for i in range(1,20)]+[fixture(20)]
        spec = {"End":0,"Dense":FULL,"Early":1}
        end,dense,early,_,winner = _price("toy",schedule_totals(rows),spec,"16",Fraction(16))
        self.assertEqual(winner["mask"], 0)
        self.assertTrue(end["constrained_best"] and end["frontier"] and early["frontier"])
        self.assertFalse(dense["frontier"])
        rows.pop(1)
        end,*_,winner = _price("toy",schedule_totals(rows),spec,"16",Fraction(16))
        self.assertFalse(end["feasible"])
        self.assertEqual(winner["mask"],1)

    def test_no_hits_and_tie_break(self):
        spec = {"End":0,"Dense":FULL}
        for rows,winner in (([fixture(1)],None),([fixture(1,0)],0)):
            output = _price("toy",schedule_totals(rows),spec,"1",Fraction(1))
            self.assertEqual(output[-1]["mask"],winner)
            self.assertEqual(output[-2]["mask"],winner)
            self.assertEqual(output[0]["feasible"],winner==0)

    def test_reproducible_and_guarded(self):
        rows = [fixture(i,5,80) for i in range(192)]
        spec = dict(check_ns=2,update_ns=7,best=[0,5,80],robust=[0,5,80],tail=[0,75,80],repaired=[0,5,75,80])
        lock = {"tasks":{"toy":spec}}
        files = produce(rows,lock,3)
        self.assertEqual(files,produce(rows[::-1],lock,3))
        self.assertEqual(set(files),{"probe.csv","NOTE.md"})
        data = list(csv.DictReader(io.StringIO(files["probe.csv"].decode())))
        self.assertEqual(len(data),6*8)
        self.assertEqual(data[-1]["price_num"],"2")
        self.assertEqual(data[-1]["price_den"],"7")
        with self.assertRaises(ValueError):
            produce(rows[1:]+[rows[-1]],lock,3)
        rows[0]["checks"].pop()
        with self.assertRaises(ValueError):
            produce(rows,lock,3)
        with self.assertRaises(ValueError):
            _mask([0,5,5,80])
