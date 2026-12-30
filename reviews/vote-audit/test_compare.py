"""Check finite-population identities against independent physical enumeration."""
import csv
from itertools import combinations, combinations_with_replacement, product
from math import isclose
from statistics import fmean, pvariance
import unittest

from audit import ROOT
from compare import budget, full_rows, load_banks, mix, risk
from subsets import Moments, subset_moments, vote_moments


def score(votes):
    highest = max(votes.count(x) for x in set(votes))
    winners = [x for x in set(votes) if votes.count(x) == highest]
    return (0 in winners) / len(winners)


def raw_moments(values):
    return Moments(fmean(values), fmean(x*x for x in values))


class VotingTests(unittest.TestCase):
    def test_physical_subsets_and_nested_subsets(self):
        for bank in combinations_with_replacement(range(4), 7):
            gold = bank.count(0)
            wrong = tuple(sorted((bank.count(x) for x in set(bank) if x), reverse=True))
            for k in (1, 2, 3, 4, 5, 6, 7):
                direct = [score(s) for s in combinations(bank, k)]
                expected = raw_moments(direct)
                for x, y in zip(vote_moments(gold, wrong, k), expected):
                    self.assertAlmostEqual(x, y)
                for n, estimate in subset_moments(gold, wrong, range(k, 8), k).items():
                    values = [fmean(score(s) for s in combinations(prefix, k))
                              for prefix in combinations(bank, n)]
                    for x, y in zip(estimate, raw_moments(values)):
                        self.assertAlmostEqual(x, y)

    def test_insufficient_data(self):
        with self.assertRaises(ValueError):
            vote_moments(2, (), 64)
        with self.assertRaises(ValueError):
            subset_moments(32, (32,), (2, 64), 64)

    def test_empirical_question_resampling(self):
        outcomes = [[.2, .5], [.3, .6], [.8, .9]]
        targets = [0., 0., 1.]
        observed = risk([raw_moments(row) for row in outcomes], targets)
        reference = fmean(targets)

        def error(x):
            return (fmean(x) - reference)**2

        fixed = [error(x) for x in product(*outcomes)]
        resampled = [error(x) for x in product(sum(outcomes, []), repeat=3)]
        self.assertAlmostEqual(observed.bias, fmean(sum(outcomes, [])) - reference)
        self.assertAlmostEqual(observed.fixed_mse, fmean(fixed))
        self.assertAlmostEqual(observed.total_mse, fmean(resampled))

    def test_shared_rounding(self):
        def errors(n):
            value = float(n == 4)
            return risk([Moments(value, value)] * 2, [0., 0.])
        self.assertEqual(mix(3.25, errors), (.25, .25, .25))

    def test_subsampling_questions(self):
        targets = [0., .5, 1., 1.]
        actual = full_rows(targets, 2)
        means = [fmean(s) for s in combinations(targets, 2)]
        self.assertAlmostEqual(actual.fixed_mse, pvariance(means))
        self.assertAlmostEqual(actual.total_mse, pvariance(targets)/2)

    def test_two_agree_rule_matches_original(self):
        for banks in load_banks().values():
            for b in banks:
                r = b.pilot
                self.assertAlmostEqual(b.adaptive(r.target, True).variance, r.corrected_variance)
                raw = b.adaptive(r.target, False)
                self.assertAlmostEqual(raw.mean - r.target, r.shortcut_bias)
                self.assertAlmostEqual(raw.variance, r.shortcut_variance)
                self.assertAlmostEqual(vote_moments(b.gold, b.wrong, 64).mean, r.target)

    def test_released_table(self):
        groups = load_banks()
        with (ROOT / "comparison.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 48)
        for row in rows:
            banks = groups[row["effort"]]
            full, used, draws = budget(banks, row["token_basis"] != "completion")
            self.assertEqual(int(row["full_tokens"]), full)
            method = row["method"]
            if not method.startswith("fixed_") and method != "complete_reference":
                self.assertTrue(isclose(float(row["expected_tokens"]), used))
            if method.startswith(("all_subsets", "equal_draws", "random_completion")):
                self.assertAlmostEqual(float(row["mean_draws"]), draws)
            if method.startswith("random_completion"):
                m = int(method.split("U")[1])
                u = (draws - m) / (64 - m)
                self.assertAlmostEqual((m*(1-u) + 64*u) * full / 64, used)
            self.assertGreaterEqual(float(row["total_rmse_pp"]), float(row["fixed_rmse_pp"]))


if __name__ == "__main__":
    unittest.main()
