import unittest

import numpy as np

import personalize as p


class Design(unittest.TestCase):
    def test_cutoff_and_negatives(self):
        rows = [(u, i, 5, (100 if u <= 3 else 200)+i)
                for u in range(1, 13) for i in range(1, 28)]
        # Existing customers cannot reappear as cold users.
        rows.extend((1, i, 5, i+300) for i in range(28, 60))
        rows = np.array(rows, dtype=np.int32)[::-1]
        for dev in (True, False):
            data = p.split(rows, dev, cutoff=150)
            self.assertEqual(data['n_items'], 59)
            self.assertEqual(len(data['targets']), 3 if dev else 6)
            self.assertTrue(np.all(data['targets'] == 20))
            events = p.observations(data, 1)
            self.assertTrue(np.array_equal(events[:, :2], data['history']))
            self.assertTrue(np.all(events[:, 2:] > events[:, 1:2]))
            self.assertTrue(np.all(events == p.observations(data, 1)))
            self.assertEqual(set(data['pairs'][:, 0]), {0, 1, 2})

    def test_design(self):
        plans = p.squares()
        self.assertEqual(len(plans), len(p.SEEDS))
        k = len(p.METHODS)
        for cad in p.CADENCES:
            for part in (plans[:k], plans[k:]):
                runs = [dict(rows)[cad] for rows in part]
                for col in zip(*runs):
                    self.assertCountEqual(col, p.METHODS)
        self.assertEqual(p.dispatch('LateWait', 17), ('Lazy', 17, True))
        self.assertEqual(p.dispatch('Jump', 11), ('Dirty', 1, True))

    def test_threshold_and_final_short_batch(self):
        plan = p.freeze([[0]*69+[10] for _ in p.PILOTS], 28)
        self.assertEqual(plan['late']['512']['start'], 2)
        self.assertEqual(plan['late']['8']['start'], 70)
        self.assertEqual(p.transfer({'plan':plan}, 56, 8), (16, 139))
        with self.assertRaises(ValueError):
            p.freeze([[0]*70 for _ in p.PILOTS], 28)


if __name__ == '__main__':
    unittest.main()
