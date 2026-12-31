import itertools
import json
import random
import unittest

from ceiling import bounds
from oracle import explain, minimum, oracle
from personalize import ROOT, CADENCES


class Certificates(unittest.TestCase):
    def test_exhaustive_schedules(self):
        # Enumerate all possible query sets, without using interval pricing.
        rng = random.Random(52418)
        for _ in range(140):
            n = rng.randint(2, 5)
            initial = rng.choices([0, 1], k=n)
            users = rng.choices(range(n), k=7)
            bits = rng.choices([0, 1], k=7)
            target = rng.randint(1, n)
            cad = rng.randint(1, 3)
            result = oracle(initial, users, bits, cad, target)
            legal = []
            for choices in itertools.product([0, 1], repeat=len(users)):
                seen = initial[:]
                truth = initial[:]
                count = 0
                for j, (u, value, query) in enumerate(zip(users, bits, choices), 1):
                    truth[u] = value
                    seen[u] = value if query else None
                    count += query
                    if j % cad and j < len(users):
                        continue
                    if seen.count(1) >= target:
                        legal.append(count)
                        break
                    if seen.count(0) <= n-target:
                        break
                else:
                    legal.append(count)
            self.assertEqual(min(legal), result['optimal'])
            gap = explain(initial, users, bits, cad, target, result)
            self.assertGreaterEqual(min(gap.values()), 0)

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            minimum([(0, 0)], [1, 1])

    def test_receipts(self):
        records = json.loads((ROOT/'bounds.json').read_text())
        trial = [json.loads(r) for r in (ROOT/'replay.jsonl').read_text().splitlines()]
        rows = {(rec['seed'], t['cadence']):t['runs'] for rec in trial for t in rec['trials']}
        self.assertEqual(len(records), len(trial)*len(CADENCES))
        for e in records:
            run = rows.pop((e['seed'], e['cadence']))
            self.assertEqual(e['stop'], run['Census']['hit'])
            self.assertEqual(e['wait'], run['Wait']['rows'])
            self.assertEqual(e['dirty'], run['Dirty']['rows'])
            self.assertEqual(e['optimal'], e['misses']+e['hits'])
            self.assertEqual(e['wait']-e['optimal'], sum(e[n] for n in (
                'extra_hits', 'extra_misses', 'misses_on_pass')))
        self.assertFalse(rows)

    def test_ceiling(self):
        self.assertAlmostEqual(bounds(2, 2)['batch_percent'], 20)
        self.assertAlmostEqual(bounds(4, 4)['batch_percent'], 900/53)
        self.assertEqual(bounds(8, 4, 0)['batch_percent'], 0)
        self.assertEqual(bounds(8, 4, 4)['batch_percent'], 0)
