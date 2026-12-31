import unittest

import numpy as np
import torch

import study


class StudyChecks(unittest.TestCase):
    def test_timing_order(self):
        for task in study.TASKS:
            order = np.array(list(study.run_order(task).values()))
            for col in order.T:
                self.assertEqual(sorted(col), sorted(study.ARMS * 4))
            for row in order:
                self.assertEqual(sorted(row), sorted(study.ARMS))

    def test_screen(self):
        model = torch.nn.Identity()
        n = study.N
        target = n - 12
        policy = dict(lengths=[1024,2048], spends=[4,6], census=256, abandon=True)
        thresholds = study.tables(target, policy)
        logits = torch.zeros(n, 2)
        for locations, outcome in (([], False), (range(15), True), (range(256,271), True),
                                   ([1000,1001,1002]+list(range(1700,1720)), True)):
            err = torch.zeros(n, dtype=torch.long)
            err[list(locations)] = 1
            parts, rejected = study.screen(model, (logits,err), target, policy, thresholds)
            self.assertEqual(outcome, rejected)
            bits = np.concatenate(parts)
            self.assertEqual(len(bits) < n, rejected)
            np.testing.assert_array_equal(study.unpack(study.pack(bits)), err[:len(bits)])

    def test_order(self):
        rank = study.ranked_ids(np.arange(study.N))
        unranked = study.shuffled(9, rank, 0)
        ids = study.shuffled(9, rank, 512)
        np.testing.assert_array_equal(ids[:512], rank[:512])
        np.testing.assert_array_equal(ids[512:], unranked[unranked < study.N-512])


if __name__ == "__main__":
    unittest.main()
