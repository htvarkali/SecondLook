"""Combinatorial tests for the validation screen. No models or training data."""

import json
import unittest
from itertools import combinations
from math import comb

from screen import boundaries


def strings(n, k):
    """Cumulative hit counts of every equally likely size-k hit set."""
    for hits in combinations(range(n), k):
        path = [0]
        for i in range(n):
            path.append(path[-1] + (i in hits))
        yield path


def enumerate_screen(n, k, looks, num, den):
    # Build the conditional distribution by scanning all full strings. Do not
    # use the marked-success recurrence, hypergeometric tails or floating point.
    active = list(strings(n, k))
    total = len(active)
    cuts, rejected = [], []
    for j, t in enumerate(looks, 1):
        counts = [0] * (t + 1)
        for path in active:
            counts[path[t]] += 1
        lost = total - len(active)
        for h, count in enumerate(counts):
            if (lost + count) * den * len(looks) > j * num * total:
                break
            lost += count
        cuts.append(h - 1)
        active = [path for path in active if path[t] >= h]
        rejected.append(total - len(active))
    return cuts, rejected, total


class BoundaryTests(unittest.TestCase):
    def test_every_small_target_and_look_set(self):
        for n in range(2, 9):
            for k in range(1, n + 1):
                for mask in range(1, 1 << (n - 1)):
                    looks = [i for i in range(1, n) if mask & (1 << (i - 1))]
                    for num, den in ((0, 1), (1, 100), (1, 5), (1, 2), (9, 10)):
                        result = boundaries(n, k, looks, num, den)
                        expected = enumerate_screen(n, k, looks, num, den)
                        actual = (
                            result["cutoffs"],
                            list(map(int, result["cumulative_reject"])),
                            int(result["total"]),
                        )
                        self.assertEqual(actual, expected, (n, k, looks, num, den))
                        self.assertEqual(result["reject"], str(expected[1][-1]))
                        self.assertEqual(result["probability"], expected[1][-1] / expected[2])

    def test_coupling_and_conservative_ties(self):
        for k in range(1, 11):
            looks = [1, 3, 8, 9]
            result = boundaries(10, k, looks, 2, 5)
            last, total = 1, 1
            for successes in range(k, 11):
                rejected = sum(
                    any(path[t] <= c for t, c in zip(looks, result["cutoffs"]))
                    for path in strings(10, successes)
                )
                ways = comb(10, successes)
                self.assertLessEqual(5 * rejected, 2 * ways)
                self.assertLessEqual(rejected * total, last * ways)
                last, total = rejected, ways
        self.assertEqual(boundaries(2, 1, [1], 1, 2)["cutoffs"], [0])
        self.assertEqual(boundaries(2, 1, [1], 4999, 10000)["cutoffs"], [-1])

    def test_one_look_matches_hypergeometric_tail(self):
        for n, k, t in ((8000, 640, 512), (8000, 2400, 512), (61, 42, 58), (17, 8, 4)):
            result = boundaries(n, k, [t])
            c = result["cutoffs"][0]
            pmf = [comb(t, h) * comb(n - t, k - h) for h in range(min(k, t) + 1)]
            self.assertEqual(sum(pmf), comb(n, k))
            self.assertEqual(sum(pmf[: c + 1]), int(result["reject"]))
            self.assertLessEqual(100 * sum(pmf[: c + 1]), comb(n, k))
            self.assertGreater(100 * sum(pmf[: c + 2]), comb(n, k))

    def test_full_population_prefix_dp(self):
        # A different integer recurrence. Extend survivors one draw at a time
        # on a moderately large n where exhaustive enumeration is infeasible.
        for n, k in ((600, 210), (600, 40), (600, 572)):
            looks = [4, 17, 54, 113, 399, 500, 578]
            result = boundaries(n, k, looks)
            active = [1]
            seen = []
            for t in range(1, looks[-1] + 1):
                active = [a + b for a, b in zip(active + [0], [0] + active)]
                if t in looks:
                    cutoff = result["cutoffs"][looks.index(t)]
                    active[: cutoff + 1] = [0] * (cutoff + 1)
                    survive = sum(a * comb(n - t, k - h) for h, a in enumerate(active[: k + 1]))
                    seen.append(comb(n, k) - survive)
            self.assertEqual(seen, list(map(int, result["cumulative_reject"])))

    def test_large_panel_export_and_tail(self):
        for n, k, cuts in [(8000, 640, [9, 60, 214]), (8000, 2400, [57, 270, 868])]:
            out = boundaries(n, k, [256, 1024, 3072])
            self.assertEqual(out["cutoffs"], cuts)
            for i, count in enumerate(out["cumulative_reject"], 1):
                self.assertLessEqual(int(count) * 300, i * comb(n, k))
        huge = boundaries(16000, 8000, [64])
        self.assertGreater(len(huge["total"]), 4300)
        self.assertEqual(json.loads(json.dumps(huge)), huge)

    def test_invalid_inputs(self):
        for args in [
            (1, 0, [1]),
            (12, 13, [3]),
            (12, 4, [0]),
            (12, 4, []),
            (12, 4, [12]),
            (12, 4, [2, 2]),
            (12, 4, [4, 2]),
            (12, 4, [2], 1, 0),
            (12, 4, [2], -1, 4),
            (12, 4, [2], 3, 3),
        ]:
            with self.assertRaises(ValueError):
                boundaries(*args)
        for args in [(False, 1, [2]), (3, 2.0, [1]), (12, 1, [False]), (12, 1, [3], 0.01, 1)]:
            with self.assertRaises(TypeError):
                boundaries(*args)


if __name__ == "__main__":
    unittest.main()
