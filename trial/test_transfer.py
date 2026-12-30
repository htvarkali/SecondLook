"""Synthetic checks for validation cost sensitivity. No archive access."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as F
from itertools import combinations, product
from unittest import TestCase

from transfer import miss_rate, ARMS, compare, cost, interval, render


def receipt(base, validate):
    return dict(
        wall_ns=base + validate, validation_ns=validate, solved=True, secondary=37, stop=100
    )


def pair(dense, twin, candidate):
    return {k: receipt(*v) for k, v in zip(("dense", "twin", "multi"), (dense, twin, candidate))}


class TransferChecks(TestCase):
    def test_all_binary_paths(self):
        for n, plan in [(10, ((2, 0), (5, 1), (9, 3))), (9, ((4, 2),)), (8, ((2, 0), (5, 0)))]:
            for h in range(n + 1):
                sets = list(combinations(range(n), h))
                rejects = sum(any(sum(i < t for i in s) <= k for t, k in plan) for s in sets)
                self.assertEqual(miss_rate(n, h, plan), F(rejects, len(sets)))

    def test_kink(self):
        # Control envelope min(10+10z, 14+2z) peaks relative to multi at z=1/2.
        group = pair((10, 10), (14, 2), (11, 6))
        self.assertEqual(interval([group], "multi", F(1)), (F(1, 4), F(3, 4)))
        self.assertEqual(interval([group], "multi"), (F(3, 7), F(23, 41)))
        self.assertFalse(compare([group], "multi")["passes_quarter"])
        group["multi"] = receipt(12, 6)
        self.assertEqual(interval([group], "multi", F(1)), (F(1, 2), F(1, 2)))

    def test_edge_cases(self):
        group = pair((20, 20), (20, 20), (19, 19))
        self.assertEqual(interval([group], "multi"), (0, 1))
        self.assertTrue(compare([group], "multi")["passes_quarter"])
        group["multi"] = receipt(25, 25)
        self.assertIsNone(interval([group], "multi"))
        group["twin"]["secondary"] += 1
        self.assertEqual(compare([group], "multi")["interval"], "undefined")
        group = pair((20, 20), (20, 20), (10, 10))
        for r in group.values():
            r.update(solved=False, stop=160)
        self.assertEqual(compare([group], "multi")["saved_25"], "")

    def test_against_all_control_choices(self):
        groups = [pair((10, 10), (14, 2), (11, 6)), pair((19, 1), (16, 6), (16, 1))]
        for factor in (F(1), F(19, 20), F(9, 10)):
            region = interval(groups, "multi", factor)
            for j in range(101):
                z = F(j, 100)
                bill = sum(cost(g["multi"], z) for g in groups)
                reference = min(
                    sum(cost(g[n], z) for n, g in zip(names, groups))
                    for names in product(("dense", "twin"), repeat=len(groups))
                )
                self.assertEqual(
                    bool(region and region[0] <= z <= region[1]), bill <= factor * reference
                )

    def test_summary_gate(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            cells = [
                dict(
                    task="fixture",
                    model=str(n),
                    seeds=list(range(16)),
                    arms={"dense": {"solves": 16}},
                )
                for n in range(4)
            ]
            rows = [
                dict(
                    task=c["task"],
                    model=c["model"],
                    seed=seed,
                    arm=arm,
                    target=640,
                    final_correct=8000,
                    **(receipt(100, 100) if arm in ARMS else receipt(100, 200)),
                )
                for c in cells
                for seed in c["seeds"]
                for arm in (*ARMS, "dense", "twin")
            ]
            blob = "\n".join(map(json.dumps, rows)).encode()
            (d / "attempts.jsonl").write_bytes(blob)
            (d / "done.json").write_text(
                json.dumps(dict(sha256=hashlib.sha256(blob).hexdigest(), count=512))
            )
            for passed in (True, False):
                (d / "analysis.json").write_text(json.dumps(dict(cells=cells, overall=passed)))
                data = render(d)
                self.assertEqual(len(data["probe.csv"].splitlines()), 25)
                self.assertEqual(b"criterion met" in data["NOTE.md"], passed)
            (d / "attempts.jsonl").write_bytes(blob + b" ")
            with self.assertRaisesRegex(ValueError, "archive changed"):
                render(d)
