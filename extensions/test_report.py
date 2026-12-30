"""Synthetic table round trips for the standalone evidence report."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from report import CELLS, METHODS, REFERENCES, SEEDS, SIZES, render


def _tables():
    tables = {name: [] for name in ("summary", "contrasts", "fallback",
                                     "gpu_summary", "gpu_contrasts")}
    for i, cell in enumerate(CELLS):
        for split, n in SIZES.items():
            primary = split == "test"
            zero = not primary and i == 0
            base = dict(cell=cell, split=split, forest_seed=0)
            for seed in SEEDS:
                for method in METHODS:
                    probe = method == "TimeRich"
                    solves = 0 if probe and zero else n // 2
                    cost = (40 + 5*seed if probe else 50) if solves else None
                    tables["summary"].append(dict(
                        cell=cell, split=split, forest_seed=seed, method=method, n=n, solves=solves,
                        warnings=9 if probe else 0, foregone=6 if probe else 0,
                        spend=solves * cost if solves else n * 34, cost=cost,
                        p_solve_160=.9375 if solves else 0., secondary=.83 if solves else None,
                        zero_hit_upper95=None if solves else 1-.05**(1/n)))
            for ref in REFERENCES:
                tables["contrasts"].append(dict(
                    **base, method="TimeRich", reference=ref, pct=None if zero else -20,
                    low=-35 if primary else None, high=(-5 if i < 6 else 0) if primary else None,
                    valid_boot=20_000 if primary else 0, n_boot=20_000 if primary else 0,
                    incremental_cell=int(i < 6) if primary else None,
                    qualifying_cell=int(i < 6) if primary else None))
            tables["fallback"].append(dict(
                **base, method="TimeRich", reference="Fixed", n=n, bound_applicable=1,
                mix_vs_timeout_ratio=1.15 if zero else .95, mc_ratio=1.151 if zero else .949,
                mc_attempts=100_000, mc_ratio_se=.0081))
        gpu = dict(cell=cell, split="timing", wave=0, forest_seed=0, target=.6)
        for m in METHODS:
            per_hit = .25 if m == "TimeRich" else .2
            tables["gpu_summary"].append(dict(**gpu, method=m, n=21, solves=10,
                                              seconds=10*per_hit, seconds_per_solve=per_hit,
                                              prefix_mismatches=int(i == 0)))
            if m != "TimeRich":
                tables["gpu_contrasts"].append(dict(**gpu, method="TimeRich", reference=m, pct=25,
                                                     low=-2, high=42, valid_boot=27, n_boot=27))
    return tables


class TestReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.rows = _tables()

    def write(self):
        for name, rows in self.rows.items():
            with (self.path / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def test_evidence_and_deterministic_order(self):
        self.write()
        result = render(self.path)
        self.assertIn("6 of 8 settings qualified", result)
        self.assertIn("update cost was met", result)
        self.assertEqual(result.count("-20.00 [-35.00, -5.00]"), 24)
        self.assertEqual(result.count("25.00 [-2.00, 42.00]"), 48)
        self.assertIn("99.84375%", result)
        self.assertIn("Digits MLP SGD | 32 | 0 | 6 | — | TimeRich", result)
        self.assertIn("-20.0 / -10.0 / 0.0", result)
        self.assertIn("1.150 | 1.151 (0.0081)", result)
        self.assertIn("Fashion CNN AdamW", result)
        self.assertNotIn("nan", result.lower())
        for rows in self.rows.values():
            rows.reverse()
        self.write()
        self.assertEqual(result, render(self.path))
        self.assertEqual(len(list(self.path.iterdir())), 5)

    def test_undefined_resample_and_threshold(self):
        for row in self.rows["contrasts"]:
            if row["split"] != "test":
                continue
            if row["cell"] == CELLS[0]:
                row.update(qualifying_cell=0, incremental_cell=0)
                if row["reference"] == "TimeControl":
                    row.update(low=None, high=None, valid_boot=19_999)
            if row["cell"] == CELLS[1]:
                row.update(qualifying_cell=0)
                if row["reference"] == "TimeCheap":
                    row.update(pct=-100/9)
        for row in self.rows["summary"]:
            if (row["cell"], row["split"], row["method"]) == (CELLS[1], "test", "TimeCheap"):
                row.update(cost=45, spend=45*row["solves"])
        self.write()
        text = render(self.path)
        self.assertIn("4 of 8 settings qualified", text)
        self.assertIn("update cost was not met", text)
        self.assertIn("Unavailable intervals totaled **1**", text)
        self.assertIn("-20.00 [—]", text)

    def test_cost_increase_and_missing_timing_interval(self):
        for row in self.rows["summary"]:
            if (row["cell"], row["method"], row["split"]) == (CELLS[-1], "Fixed", "test"):
                row.update(cost=32, spend=row["solves"] * 32)
        for row in self.rows["contrasts"]:
            if (row["cell"], row["reference"], row["split"]) == (CELLS[-1], "Fixed", "test"):
                row.update(pct=25, low=5, high=40)
        self.rows["gpu_contrasts"][0].update(low=None, high=None, valid_boot=26)
        self.write()
        text = render(self.path)
        self.assertIn("**1** favored the comparator", text)
        self.assertIn("25.00 [5.00, 40.00]", text)
        self.assertIn("25.00 [—]", text)

    def test_reject_partial_or_duplicate_tables(self):
        last = self.rows["summary"].pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "missing"):
            render(self.path)
        self.rows["summary"].extend([last, last])
        self.write()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            render(self.path)

    def test_reject_misreported_qualification_or_bounds(self):
        first = self.rows["contrasts"][0]
        first.update(qualifying_cell=0)
        self.write()
        with self.assertRaisesRegex(ValueError, "qualification"):
            render(self.path)
        first.update(qualifying_cell=1, valid_boot=19_999)
        self.write()
        with self.assertRaisesRegex(ValueError, "interval"):
            render(self.path)

    def test_do_not_mask_incomplete_or_mixed_gpu_runs(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "cohorts"):
            self.rows["gpu_summary"][0].update(wave=1)
            self.write()
            render(self.path)
        (self.path / "gpu_summary.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            render(self.path, allow_missing_gpu=True)
        (self.path / "gpu_contrasts.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            render(self.path)
        self.assertIn("Device results are unavailable", render(self.path, allow_missing_gpu=True))


if __name__ == "__main__":
    unittest.main()
