"""Deployment bookkeeping tests with an in-memory backend and no GPU work."""
from collections import Counter
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from decisions import METHODS
from timing import _orders, run_timing, summarize


class Backend:
    T, D = 10, 80

    def __init__(self):
        self.calls = []
        self.controls = []
        self.tensors = Mock(return_value=object())
        self.device = "mps"
        self.diverge = False
        self.wrong_hit = False

    def seed_of(self, cell, split, index, wave):
        return 100000*wave + {"timing": 0, "warm": 50000}[split] + index

    def attempt(self, cell, seed, data, target, method, policy, control=False):
        if control:
            self.controls.append((seed, method, policy))
        self.calls.append((seed, method, target))
        i = seed % 50000
        observed = []
        hit, warning = None, False
        stop = policy.choices[method].cutoff
        for step in range(0, stop+1, 5):
            accuracy = .95 if step >= (0, 10, 15, 90)[i % 4] else .1
            if self.diverge and method == "MissCheap" and i == 2 and step == 0:
                accuracy = .2
            observed.append(accuracy)
            if accuracy >= target:
                hit = step
                break
            if step == self.T and method != "Fixed":
                if policy.predict_one(method, [[0]], [[0, 1]]) == self.T:
                    warning = True
                    break
        elapsed = 1000. if target > 1 else i+1.
        return dict(seconds=elapsed, device=self.device, parameters=8,
                    hit=0 if self.wrong_hit else hit, warning=warning, stop=step, accuracy=observed)


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.backend = Backend()
        self.policy = SimpleNamespace(
            t=10, deadline=80, choices={k: SimpleNamespace(cutoff=20) for k in METHODS},
            predict_one=Mock(side_effect=lambda k, x, y: 10 if k == "TimeRich" else 20))

    def collect(self, n=4, control=None):
        with patch.dict(sys.modules, training=self.backend):
            return list(run_timing("digits_conv_sgd", self.policy, .85, n, root="stub", wave=2, control_policy=control))

    def test_warm_seeds_are_disjoint_and_costs_excluded(self):
        rows = self.collect()
        self.backend.tensors.assert_called_once_with("digits", "mps", root="stub")
        self.assertEqual(len(rows), 4*len(METHODS))
        self.assertEqual(self.backend.calls[:len(METHODS)], [(250000+j, k, 2.) for j,k in enumerate(METHODS)])
        self.assertEqual(self.policy.predict_one.call_count, (len(METHODS)-1)*3)
        for i in range(4):
            block = [r for r in rows if r["index"] == i]
            self.assertEqual({r["seed"] for r in block}, {200000+i})
            self.assertEqual({r["method"] for r in block}, set(METHODS))
            self.assertEqual([r["position"] for r in block], list(range(len(METHODS))))
            self.assertTrue(all(r["prefix_match"] == 1 for r in block))

    def test_balanced_random_orders_repeat_by_seed(self):
        orders = list(_orders(23, 7))
        self.assertEqual(orders, list(_orders(23, 7)))
        self.assertNotEqual(orders, list(_orders(23, 9)))
        self.assertEqual(len(orders), 23)
        for j in range(len(METHODS)):
            counts = Counter(order[j] for order in orders)
            self.assertTrue(all(counts[k] in (3, 4) for k in METHODS))
            for i in range(0, 18, 6):
                self.assertEqual({order[j] for order in orders[i:i+6]}, set(METHODS))

    def test_seventh_arm_uses_the_control_policy_only(self):
        control = SimpleNamespace(t=10, deadline=80, choices={"TimeRich": SimpleNamespace(cutoff=30)},
                                  predict_one=Mock(return_value=30))
        rows = self.collect(7, control)
        comparison = [r for r in rows if r["method"] == "TimeControl"]
        self.assertEqual((len(rows), len(comparison), len(self.backend.controls)), (49, 7, 8))
        self.assertEqual({r["position"] for r in comparison}, set(range(7)))
        self.assertTrue(all(k == "TimeRich" and p is control for _, k, p in self.backend.controls))
        self.assertTrue(all(r["cutoff"] == 30 and not r["warning"] for r in comparison))
        self.assertEqual(sum(r["measured"] for r in comparison), 3)
        self.assertEqual(sum(r["warning"] for r in rows if r["method"] == "TimeRich"), 3)

    def test_first_hit_zero_and_abandoned_work(self):
        rows = self.collect()
        summary = {r["method"]: r for r in summarize(rows)}
        self.assertTrue(all(r["seconds"] == 10 and r["early"] == 2 for r in summary.values()))
        self.assertEqual(summary["Fixed"]["seconds_per_solve"], 10/3)
        self.assertEqual(summary["Fixed"]["accepted"], 2)
        rich = summary["TimeRich"]
        self.assertEqual((rich["solves"], rich["warnings"], rich["accepted"]), (2, 2, 0))
        self.assertEqual((rich["abandoned_seconds"], rich["seconds_per_solve"]), (7, 5))
        self.assertEqual(rich["measured"], 2)
        no_hits = summarize([r for r in rows if r["index"] == 3])
        self.assertTrue(all(r["seconds_per_solve"] is None for r in no_hits))
        self.assertEqual(summarize(rows), summarize([{k: str(v) for k,v in r.items()} for r in rows]))
        with self.assertRaises(ValueError):
            summarize(rows + rows)

    def test_discrepant_prefix_is_visible_for_whole_pairing_block(self):
        self.backend.diverge = True
        rows = self.collect()
        self.assertEqual([r["index"] for r in rows if not r["prefix_match"]], [2]*len(METHODS))
        self.assertTrue(all(r["prefix_mismatches"] == 1 for r in summarize(rows)))

    def test_backend_and_hit_validation(self):
        self.backend.device = "cpu"
        with self.assertRaises(RuntimeError):
            self.collect()
        self.backend.device = "mps"
        self.backend.wrong_hit = True
        with self.assertRaises(ValueError):
            self.collect()


if __name__ == "__main__":
    unittest.main()
