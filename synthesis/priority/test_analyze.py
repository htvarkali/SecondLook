"""Synthetic checks only. Does not read any measured or development records."""
import json
import math
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

if __package__:
    from . import analyze as a
else:
    import analyze as a


def packed(data):
    return np.packbits(data).tobytes().hex()


class AnalysisTests(unittest.TestCase):
    def test_rejection(self):
        for size in range(1, 13):
            for n in range(1, size+1):
                for k in range(size+1):
                    for x in range(n+1):
                        prob = sum(math.comb(k, j)*math.comb(size-k, n-j)
                                   for j in range(x, n+1))/math.comb(size, n)
                        for spend in (1, 10, 320, 750):
                            self.assertEqual(a.reject(size, k, n, x, spend), prob <= spend/1000)
        self.assertTrue(a.reject(1000, 1, 1, 1, 1))

    def test_paid_quit(self):
        spec = dict(census=256, lengths=[1024, 3072], spends=[3,7], abandon=True)
        err = np.zeros(a.N, dtype=np.uint8)
        self.assertEqual(a.replay(err, spec, 2), ([1024, a.N-1024], False))
        err[256] = 1
        self.assertEqual(a.replay(err, spec, 2), ([1024, 2048, a.N-3072], False))
        err[:4] = 1
        self.assertEqual(a.replay(err, spec, 2), ([1024], True))

    def test_paired_bootstrap(self):
        times = np.arange(1, 21)
        hits = np.ones(20, int)
        indices = np.random.default_rng(4).integers(20, size=(100,20))
        report = a.contrast((times, hits), (2*times, hits), indices)
        self.assertEqual(report["ci975"], [50., 50.])
        self.assertEqual(report["halves"], [50.,50.])
        missing = a.contrast((times,hits), (times,0*hits), indices)
        self.assertEqual(missing["undefined"],100)
        self.assertIsNone(missing["percent"])

    def test_verified_passing_and_discrepancy(self):
        errors = np.zeros(a.N, np.uint8)
        errors[72:106] = 1
        rank = np.arange(a.N)
        ids = a.ordering(rank, 82100, 256)
        self.assertEqual(len(np.unique(ids)), a.N)
        spec = dict(census=256, lengths=[2048], spends=[10], abandon=False)
        plan = dict(policy={"priority_one":spec}, target=a.N-34, start=480)
        check = dict(lengths=[2048,a.N-2048], step=480, train_ns=60, check_ns=10,
                     rejected=False, errors=packed(errors[ids]))
        row = dict(seed=82100, arm="priority_one", hit=480, checks=[check],
                   setup_ns=1, wall_ns=72, through_ns=72)
        args = (row,{480:errors},plan,rank,{2048:2, a.N-2048:7})
        self.assertEqual(a.audit(*args)["mismatches"], 0)
        self.assertEqual(a.audit(*args)["verified"], 1)
        errors[-1] = 1
        self.assertEqual(a.audit(*args)["mismatches"], 1)
        self.assertEqual(a.audit(*args)["verified"], 0)
        check["rejected"] = True
        with self.assertRaises(ValueError):
            a.audit(*args)

    def test_full_trajectory_late_losses(self):
        grid = [dict(step=i, train_ns=10, check_ns=5, errors=packed([j]*a.N))
                for i,j in zip([448,464,480], [0,0,1])]
        path = dict(checks=grid, hit=448, setup_ns=2)
        late = a.delays([path], dict(start=448, target=a.N))
        self.assertEqual(late[464]["ms_per_hit"], 27/1e6)
        self.assertEqual(late[464]["total_delay_updates"],16)
        self.assertEqual(late[480]["lost"],1)
        self.assertIsNone(late[480]["ms_per_hit"])

    @patch.object(a, "read")
    def test_forecast(self, reader):
        packed_panel = packed([0]*a.N)
        reader.side_effect = [dict(errors=[packed_panel]*4),
                              {str(i):[10]*12 for i in range(1024,a.N+1,1024)}]
        rows = [dict(task="digits", seed=seed, setup_ns=10,
                     checks=[dict(step=s, errors=packed_panel, train_ns=30)
                             for s in range(80,481,16)]) for seed in range(81100,81112)]
        folder = MagicMock()
        folder.__truediv__.return_value.read_text.return_value = "\n".join(map(json.dumps,rows))
        spec = dict(census=0,lengths=[1024],spends=[10],abandon=False,
                    predicted_ns=20, predicted_images=a.N)
        plan = dict(policy={k:spec for k in a.ARMS[1:]}, start=80, target=a.N,
                    forecast_ns_per_hit={k:50 if k=="full" else 60 for k in a.ARMS},
                    forecast_saving={k:0 if k=="full" else -20 for k in a.ARMS},
                    hits=12, checks=12)
        with patch.object(a,"DEV",folder):
            a.audit_forecast("digits",plan)

    @patch.object(a, "read")
    def test_end_to_end(self, reader):
        errors = packed(np.zeros(a.N, np.uint8))
        reader.side_effect = [dict(errors=[errors]*4, training_ns=100,rank_ns=60),
                              {str(i):[10]*12 for i in range(1024,a.N+1,1024)}]
        spec = dict(census=0,lengths=[1024],spends=[10],abandon=False)
        plan = dict(policy={k:spec for k in a.ARMS[1:]}, start=480, target=a.N-50,
                    forecast_ns_per_hit=dict.fromkeys(a.ARMS,100),
                    forecast_saving=dict.fromkeys(a.ARMS,0))
        rows = {}
        for s in a.SEEDS:
            for arm in a.ARMS:
                check = dict(step=480, lengths=[a.N] if arm=="full" else [1024,a.N-1024],
                             errors=errors, rejected=False, train_ns=50, check_ns=10)
                elapsed = 80 if arm == a.PRIMARY else 100
                rows[s,"digits",arm] = dict(arm=arm, seed=s, hit=480, checks=[check], setup_ns=10,
                                            wall_ns=elapsed, through_ns=elapsed)
        report = a.summarize("digits",rows,plan)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["pass_gate"])
        self.assertEqual(len(report["identical"]),6)
        self.assertAlmostEqual(report["primary_vs"]["full"]["percent"], 20)


if __name__ == "__main__":
    unittest.main()
