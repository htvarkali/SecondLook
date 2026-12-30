import json
import unittest
from itertools import combinations
from pathlib import Path

from opportunity import opportunity


def stopping_vector(rows, grid, target):
    return tuple(
        next((x["step"] for x in row["checks"] if x["step"] in grid and x["count"] >= target), None)
        for row in rows
    )


class TestOpportunity(unittest.TestCase):
    def test_enumerate(self):
        path = Path(__file__).resolve().parents[1] / "transferlab/results/attempts.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        dense = tuple(x["step"] for x in rows[0]["checks"])
        for grid in (dense, dense[1::2]):
            masks = [set(c) for i in range(1, len(grid) + 1) for c in combinations(grid, i)]
            for target in sorted({1, 6000} | {x["count"] + 1 for r in rows for x in r["checks"]}):
                ends = stopping_vector(rows, grid, target)
                result = opportunity(rows, grid, target, 10, 9)
                if set(ends) == {None}:
                    self.assertIsNone(result)
                    continue
                candidates = [mask for mask in masks if stopping_vector(rows, mask, target) == ends]
                self.assertEqual(set.intersection(*candidates), set(result[3]))
                self.assertIn(set(result[3]), candidates)
                self.assertLessEqual(result[5], result[6])
                self.assertEqual(
                    min(
                        sum(step <= stop for stop in (v or 1200 for v in ends) for step in mask)
                        for mask in candidates
                    ),
                    result[1],
                )
