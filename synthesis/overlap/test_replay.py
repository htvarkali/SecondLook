"""Offline checks for the pilot and the count bounds."""

import hashlib
from itertools import combinations
import unittest
from unittest.mock import mock_open, patch

import replay


class PilotTests(unittest.TestCase):
    def test_inputs(self):
        hashes = {
            "phases.csv": "87ab1be67f336563f8c4ac30d9893daedc4741cfaf7f29f605a895a5b69d4ded",
            "PREREG.md": "acc0bc3aacc75ed2689d913af6bd275e5066675a1b1fa57b534efb81a30fd612",
            "prices.json": "4d52768b134229982800b4637801c7246b9e9ab3f9b04f61a6233ed91f4bd2ae",
            "predicted.csv": "26c64dce5c84d370531b682be24181ff4a3b2d135989606d1d9d92a5e5789512",
            "timed.csv": "ca5378e235850a8e1dc7d6665d9b4d41a1407f4291509a25dba1af8f73cbeffb",
        }
        for name, expected in hashes.items():
            normalized = (replay.DATA / name).read_text(encoding="utf-8").encode()
            self.assertEqual(hashlib.sha256(normalized).hexdigest(), expected, name)

    def test_invalid_tables(self):
        path = replay.DATA / "timed.csv"
        rows = path.read_text(encoding="utf-8").splitlines()
        for row, reason in (
            (rows[1], "repeated"), ("0,5,full,nan", "Invalid duration"),
            ("0,40,screen6,-1", "Invalid duration"), ("0,4,screen0,1", "Unexpected"),
        ):
            with patch("pathlib.Path.open", mock_open(read_data="\n".join(rows[:2]+[row]))):
                with self.assertRaisesRegex(ValueError, reason):
                    replay.load_table(path, True)
        with patch("pathlib.Path.open", mock_open(read_data="\n".join(rows[:-1]))):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                replay.load_table(path, True)

    def test_all_placements(self):
        for failures in range(10):
            for rejected in range(failures+1):
                for skipped in range(failures+1):
                    actual = {
                        sum(i >= skipped for i in placement)
                        for placement in combinations(range(failures), rejected)
                    }
                    lo, hi = replay.retained_bounds(failures, skipped, rejected)
                    self.assertEqual(actual, set(range(lo, hi+1)))
        self.assertEqual(replay.mask(0, 3), {1, 4, 7})
        self.assertEqual(replay.mask(3, 3), {4, 6, 8})

    def test_pilot(self):
        result = replay.audit()
        self.assertEqual(len(result["misses_over_two_points"]), 10)
        self.assertEqual(result["wrong_sign"], [(5, "screen0"), (40, "screen0"), (40, "screen3")])
        self.assertEqual(result["wrong_order"], [])

    def test_drift_and_block_spread(self):
        result = replay.audit()
        summary = result["diagnostic"]
        self.assertEqual(summary["load_range"], [4.37, 16.18])
        for gap, step, check in [(5, 7.797, 95.895), (40, 11.7935, 81.39)]:
            self.assertAlmostEqual(summary["median_step_ms"][gap], step)
            self.assertAlmostEqual(summary["median_full_ms"][gap], check)
        self.assertEqual([round(x, 2) for x in result["mean_time_excess_pct"]], [7.28, 25.85])
        spread = result["block_range_vs_full_pct"][40]["screen9"]
        self.assertEqual([round(x, 2) for x in spread], [-41.51, 25.66])

    def test_incomplete_diagnostic(self):
        path = replay.DATA / "phases.csv"
        rows = path.read_text(encoding="utf-8").splitlines()
        for values, reason in [(rows[:-1], "Incomplete"), (rows + rows[1:2], "Repeated")]:
            with patch("pathlib.Path.open", mock_open(read_data="\n".join(values))):
                with self.assertRaisesRegex(ValueError, reason):
                    replay.diagnostic(path)

    def test_incremental_contrasts(self):
        contrasts = replay.audit()["late_comparisons"]
        for gap, expected in (
            (5, [-4.28, 13.76, 13.76, 7.75, 16.14, 6, 14.41, 17.57]),
            (40, [-1.40, 4.51, 4.51, 2.54, 2.53, 4, -2.32, 6.06]),
        ):
            row = contrasts[gap]
            estimates = [*row["range_pct"], row["scripted_pct"], row["preserved_pct"],
                         row["observed_scripted_pct"], row["wins"], *row["omit_one_pct"]]
            self.assertEqual([round(v, 2) for v in estimates], expected)


if __name__ == "__main__":
    unittest.main()
