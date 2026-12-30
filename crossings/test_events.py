"""Synthetic protocol checks only. No training or file inputs."""

import json
import unittest
from itertools import pairwise, product

if __package__:
    from .event_report import _scan, _wilson, event_report
else:
    from event_report import _scan, _wilson, event_report


def _row(a=(0, 21, 10), b=None, ce=None, cell=0, start=0):
    """Extend short count sequences by holding the last observation."""
    b = a if b is None else b
    return {
        "task": "cifar10" if cell < 2 else "cifar100",
        "model": "residual" if cell % 2 else "plain",
        "seed": 84000 + 1000 * cell + start,
        "a_hits": [*a, *([a[-1]] * (17 - len(a)))],
        "b_hits": [*b, *([b[-1]] * (17 - len(b)))],
        "train_ce": list(range(17, 0, -1)) if ce is None else ce,
    }


def _one(**kwargs):
    records, _ = event_report([_row(**kwargs)])
    return records[0]


class EventTest(unittest.TestCase):
    def test_ceiling_and_earliest_tie_before_panel_b(self):
        # Both A drops are 11. Only the later one would confirm, so no switch.
        r = _one(a=(0, 21, 10, 50, 39), b=(0, 15, 5, 50, 39))
        self.assertEqual((r["j"], r["k"], r["a_drop"]), (1, 16, 11))
        self.assertTrue(r["candidate"])
        self.assertFalse(r["confirmed"])
        self.assertTrue(r["a_recovered"])
        r = _one(a=(0, 21, 10, 50, 38))
        self.assertEqual((r["j"], r["k"]), (3, 44))

    def test_strict_first_hit_and_endpoint_rules(self):
        self.assertFalse(_one(a=(30, 20))["candidate"])
        self.assertFalse(_one(a=(15, 20, 10))["candidate"])
        self.assertFalse(_one(a=(0, 20, 11))["candidate"])
        r = _one(a=[0] * 15 + [20, 10])
        self.assertEqual(r["j"], 15)
        self.assertTrue(r["both_unrecovered"])
        self.assertTrue(r["both_below_end"])
        self.assertTrue(r["confirmed"])

    def test_local_loss_cutoff_and_nonmonotonic_training(self):
        ce = [0.9, 1.0] + [0.999999] * 15
        self.assertFalse(_one(ce=ce)["candidate"])
        ce[2] = 0.9999989
        r = _one(ce=ce)
        self.assertTrue(r["confirmed"])
        self.assertFalse(r["ce_nonincreasing"])
        self.assertFalse(r["ce_strict"])
        self.assertEqual(r["ce_drop"], 0.0000011)
        plateau = _one(ce=[2, 2] + [1] * 15)
        self.assertTrue(plateau["ce_nonincreasing"])
        self.assertFalse(plateau["ce_strict"])

    def test_b_confirmation_and_agreement(self):
        r = _one(b=(16, 16, 6))
        self.assertTrue(r["confirmed"])
        self.assertFalse(r["first_agree"])
        self.assertEqual(r["b_first"], 0)
        self.assertTrue(r["both_unrecovered"])
        self.assertFalse(_one(b=(0, 16, 7))["confirmed"])
        self.assertFalse(_one(b=(0, 26, 16))["confirmed"])
        self.assertIsNone(_one(b=(0,))["b_first"])
        self.assertTrue(_one(b=(0, 16, 6))["first_agree"])

    def test_both_end_below_after_recovery(self):
        r = _one(a=(0, 21, 10, 16, 0), b=(0, 25, 7))
        self.assertTrue(r["a_recovered"])
        self.assertFalse(r["b_recovered"])
        self.assertTrue(r["both_below_end"])
        self.assertFalse(r["both_unrecovered"])

    def test_fixed_thresholds_distinguish_repeated_and_terminal_losses(self):
        r = _one(a=(200, 199, 201, 190), b=(0, 300, 280, 310))
        self.assertEqual(
            r["fixed"]["a"]["200"],
            {
                "first": 0,
                "changes": 3,
                "losses": 2,
                "recovered": True,
                "terminal": True,
            },
        )
        self.assertTrue(r["fixed"]["b"]["300"]["recovered"])
        self.assertFalse(r["fixed"]["b"]["300"]["terminal"])
        self.assertIsNone(r["fixed"]["b"]["400"]["first"])
        self.assertEqual(set(_one(cell=2)["fixed"]["a"]), {"40", "80", "120"})

    def test_threshold_scan_reuses_smallest_maximizer(self):
        a, b = [30, 70] * 4, [32, 68] * 4
        r = _one(a=a, b=b)
        self.assertEqual((r["scan_k"], r["scan_a_changes"], r["scan_b_changes"]), (31, 7, 0))
        self.assertFalse(r["scan_replicated"])
        self.assertTrue(_one(a=a)["scan_replicated"])
        for prefix in product((0, 1, 42, 1000), repeat=3):
            counts = [*prefix, *([prefix[-1]] * 14)]
            changes = [
                sum((x >= k) != (y >= k) for x, y in pairwise(prefix)) for k in range(1, 1001)
            ]
            self.assertEqual(_scan(counts), (changes.index(max(changes)) + 1, max(changes)))

    def test_predeclared_gate_and_missing_start(self):
        rows = [
            _row(cell=c, start=s, b=None if s < 4 and c < 3 else (0,))
            for c in range(4)
            for s in range(16)
        ]
        records, report = event_report(reversed(rows))
        self.assertIn("**Criterion met.** 3/4", report)
        self.assertIn("4/4", report)
        self.assertNotIn("0/0", report)
        self.assertEqual(records[0]["seed"], 84000)
        self.assertEqual(records[-1]["seed"], 87015)
        json.dumps(records, allow_nan=False)
        self.assertIn("positive verdict blocked", event_report(rows[:-1])[1])
        rows[0] = _row(a=(0,))
        self.assertIn("**Criterion not met.** 2/4", event_report(rows)[1])

    def test_intervals_and_empty_input(self):
        self.assertEqual(_wilson(0, 16), "0.0%–19.4%")
        self.assertEqual(_wilson(16, 16), "80.6%–100.0%")
        records, report = event_report([])
        self.assertEqual(records, [])
        self.assertIn("Incomplete study", report)
        self.assertNotIn("0/0", report)

    def test_bad_inputs(self):
        for key, value in (
            ("seed", 84016),
            ("seed", 85000),
            ("model", "other"),
            ("a_hits", [0] * 16),
            ("b_hits", [1001] * 17),
            ("train_ce", [float("nan")] * 17),
            ("a_hits", [True] * 17),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                event_report([dict(_row(), **{key: value})])
        with self.assertRaises(ValueError):
            event_report([_row(), _row()])


if __name__ == "__main__":
    unittest.main()
