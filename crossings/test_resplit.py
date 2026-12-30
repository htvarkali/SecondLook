"""Synthetic integration checks for the conditional image analysis."""

import unittest
from copy import deepcopy

from repartition import draw_panels
from resplit import DRAWS, analyze, markdown, original_prices
from test_repartition import records


class AnalysisTests(unittest.TestCase):
    def test_repartition_to_markdown(self):
        rows = records()
        for r in rows:
            r.update(update_ns=[12] * 16, a_ns=[3] * 17)
        sample = next(draw_panels(rows, draws=1))
        result = analyze(sample, original_prices(rows), 0)
        self.assertFalse(result["criterion"])
        self.assertTrue(
            all(
                v == "no_hit"
                for c in result["cells"]
                for pair in c["fixed"].values()
                for v in pair.values()
            )
        )
        batch = [dict(deepcopy(result), draw=j) for j in range(DRAWS)]
        text = markdown(batch)
        self.assertIn("0 of 256", text)
        self.assertEqual(text.count("| 256 | 256 | 0 | 0 | 0 | 0 | 0 |"), 12)
        with self.assertRaises(ValueError):
            markdown(batch[:-1])

    def test_frequency_boundary(self):
        rows = records()
        for i, row in enumerate(rows):
            row.update(update_ns=[12] * 16, a_ns=[3] * 17, train_ce=list(range(17, 0, -1)))
            if i // 16 < 3 and i % 16 < 4:
                row.update(a_hits=[0, 45] + [24] * 15, b_hits=[0, 46] + [22] * 15)
        self.assertTrue(analyze(rows, original_prices(rows), 0)["criterion"])
        rows[0]["b_hits"] = [0] * 17
        self.assertFalse(analyze(rows, original_prices(rows), 0)["criterion"])
