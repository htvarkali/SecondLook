"""Synthetic-only accounting, separation and paired interval checks."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from decisions import METHODS, MULTIPLIERS, _targets, _time_outputs, fit, paired, summarize


def cohort(hits):
    hits = np.asarray(hits)
    x = np.zeros((len(hits), 1))
    # A predetermined two-group signal. No feature is computed from an outcome.
    return hits, x, np.column_stack((x, np.arange(len(hits)) % 2))


def example():
    return fit(cohort([15, 90]*40), cohort([15, 90]*20),
               t=10, deadline=100, cutoffs=[100, 15, 15], h=1, trees=8, seed=13)


class DecisionsTests(unittest.TestCase):
    def test_work_targets_and_censoring(self):
        observed = _targets(np.array([15, 90, 101]), np.array([15, 100]), 10)
        np.testing.assert_allclose(observed, [[1, 1, 1, 5/90], [0, 1, 1, 80/90], [0, 0, 1, 1]])

    def test_work_equals_integrated_survival_on_complete_monitoring_grid(self):
        rng = np.random.default_rng(27)
        cuts = np.arange(15, 85, 5)

        def sample(n):
            times = rng.choice([0, 10, *cuts, np.inf], size=n)
            cheap = rng.random((n, 15))
            return times, cheap, np.column_stack((cheap, rng.random((n, 4))))

        train, tune, probe = sample(160), sample(80), sample(40)
        policy = fit(train, tune, t=10, deadline=80, cutoffs=cuts, h=4, trees=24, seed=25)
        for method, x in zip(("TimeCheap", "TimeRich"), probe[1:]):
            p, actual_work = _time_outputs(policy.models[method], x, cuts, 10)
            previous = np.column_stack((np.zeros(len(x)), p[:, :-1]))
            integrated = 5 * np.cumsum(1 - previous, axis=1)
            np.testing.assert_allclose(actual_work, integrated, atol=1e-12, rtol=0)

    def test_speed_signal_even_when_every_run_solves_by_deadline(self):
        policy = example()
        # No miss classifier can distinguish these groups from the common label.
        # At c=15 the rich time rule keeps group 0, rejecting group 1 at t=10.
        self.assertEqual(policy.fit_value, 30)
        self.assertEqual(policy.spec()["cutoffs"], [15, 100])
        rows = policy.evaluate(cohort([15, 90]*10))
        self.assertEqual(tuple(rows), METHODS)
        np.testing.assert_array_equal(rows["TimeRich"]["planned"], [15, 10]*10)
        costs = {r["method"]: r["cost"] for r in summarize(rows)}
        self.assertEqual(costs, dict(Fixed=30, MissCheap=30, MissRich=32, TimeCheap=30, TimeRich=27, Progress=30))

    def test_progress_uses_t_accuracy_and_continues_exact_ties(self):
        for width in (1, 3, 15, 22):
            h, _, z = cohort([np.inf, 15]*20)
            x = np.zeros((len(h), width))
            j = 11 if width >= 15 else 0
            x[:, j] = [.25, .75]*20
            policy = fit((h, x, z), (h, x, z), t=10, deadline=100,
                         cutoffs=[15, 100], h=1, trees=4)
            self.assertEqual(policy.choices["Progress"].threshold, .75)
            positions = x[:3].copy()
            positions[:, j] = [.749, .75, .751]
            np.testing.assert_array_equal(policy.predict(positions, z[:3])["Progress"], [10, 15, 15])
            self.assertEqual(policy.predict_one("Progress", positions[1:2]), 15)
        self.assertEqual(example().choices["Progress"].threshold, 0.)

    def test_time_multiplier_and_cutoff_match_brute_force(self):
        train = cohort([15, 90, 30, 90, 15, np.inf]*20)
        tune = cohort([15, 30, 30, 90, 15, np.inf]*10)
        cuts = [15, 30, 100]
        policy = fit(train, tune, t=10, deadline=100, cutoffs=cuts, h=2, trees=16, seed=4)
        for method, matrix, fee in (("TimeCheap", tune[1], 0.), ("TimeRich", tune[2], 2.)):
            prob, frac = np.split(policy.models[method].predict(matrix), 2, axis=1)
            candidates = []
            for multiplier in MULTIPLIERS:
                for j, c in enumerate(cuts):
                    use = multiplier * policy.fit_value * prob[:, j] > frac[:, j] * (c-10)
                    planned = np.where(use, c, 10)
                    n = (tune[0] <= planned).sum()
                    if n:
                        spend = (np.minimum(tune[0], planned) + fee).sum()
                        candidates.append((spend/n, multiplier, c))
            choice = policy.choices[method]
            self.assertEqual((choice.multiplier, choice.cutoff), min(candidates)[1:])
            self.assertEqual(policy.spec()["choices"][method]["multiplier"], choice.multiplier)
        self.assertEqual(example().choices["TimeRich"].multiplier, .5)

    def test_first_hits_override_warnings_and_charges(self):
        data = cohort([0, 10, 15, np.inf, 11, 11])
        for x in data[1:]:
            x[:2] = np.nan  # unavailable observations after solving
        actual = example().evaluate(data)
        np.testing.assert_array_equal(actual["TimeRich"]["warning"], [0, 0, 0, 1, 0, 1])
        np.testing.assert_array_equal(actual["TimeRich"]["success"], [1, 1, 1, 0, 1, 0])
        np.testing.assert_array_equal(actual["TimeRich"]["cost"], [0, 10, 16, 11, 12, 11])
        for key, r in actual.items():
            paid = [0, 0, 1, 1, 1, 1] if key.endswith("Rich") else [0]*6
            np.testing.assert_array_equal(r["surcharge"], paid)
            np.testing.assert_array_equal(r["measured"], paid)

    def test_scalar_and_batch_agree_without_running_other_models(self):
        policy = example()
        _, x, z = cohort([15, 90]*4)
        expected = policy.predict(x, z)
        for key in METHODS:
            single = [policy.predict_one(key, x[j:j+1], z[j:j+1] if key.endswith("Rich") else None)
                      for j in range(len(x))]
            np.testing.assert_array_equal(expected[key], single)
        with patch.object(policy.models["TimeRich"], "predict", side_effect=AssertionError):
            self.assertEqual(policy.predict_one("TimeCheap", x[:1]), 15)

    def test_test_labels_do_not_change_actions_or_specification(self):
        policy = example()
        before = json.dumps(policy.spec(), sort_keys=True, allow_nan=False)
        a = policy.evaluate(cohort([15, 90]*10))
        b = policy.evaluate(cohort([np.inf, 11]*10))
        for method in METHODS:
            np.testing.assert_array_equal(a[method]["planned"], b[method]["planned"])
        self.assertEqual(before, json.dumps(policy.spec(), sort_keys=True, allow_nan=False))
        self.assertEqual(policy.spec(), example().spec())

    def test_tune_labels_cannot_change_estimated_value(self):
        a = example()
        b = fit(cohort([15, 90]*40), cohort([11, 11]*20),
                t=10, deadline=100, cutoffs=[15, 100], h=1, trees=8, seed=13)
        self.assertEqual(a.fit_value, b.fit_value)
        features = cohort([15, 90])[2]
        np.testing.assert_array_equal(a.models["TimeRich"].predict(features),
                                      b.models["TimeRich"].predict(features))

    def test_miss_classifier_and_explicit_tuning_grid(self):
        train = cohort([15, np.inf]*60)
        tune = cohort([15, np.inf]*18)
        policy = fit(train, tune, t=10, deadline=100, cutoffs=[15, 50, 100], h=2, trees=8)
        choice = policy.choices["MissRich"]
        y, _, x = tune
        score = policy.models["MissRich"].predict_proba(x)[:, 1]
        grid = [*np.quantile(score, np.linspace(.20, .98, 40)), 2.]
        brute = []
        for index, threshold in enumerate(grid):
            for c in (15, 50, 100):
                stop = np.where(score >= threshold, 10, c)
                wins = (y <= stop).sum()
                if wins:
                    brute.append(((np.minimum(stop, y) + 2).sum() / wins, index, c))
        _, order, limit = min(brute)
        self.assertEqual((choice.cutoff, choice.threshold), (limit, grid[order]))
        self.assertEqual(policy.predict_one("MissRich", x[1:2, :1], x[1:2]), 10)

    def test_all_misses_and_no_survivors_fallback(self):
        missed = cohort([10**9, np.inf]*8)
        early = cohort([0, 10]*8)
        for data in (missed, early):
            policy = fit(data, data, t=10, deadline=100, cutoffs=[25, 100], h=1, trees=8)
            json.dumps(policy.spec(), allow_nan=False)
            self.assertTrue(all(c.fallback for k, c in policy.choices.items() if k != "Fixed"))
            result = policy.evaluate(missed)
            self.assertTrue(all(r["cost"] is None for r in summarize(result)))
            ci = paired(result, "TimeRich", "Fixed", B=30)
            self.assertIsNone(ci["pct"])
            self.assertIsNone(ci["low"])
            self.assertEqual(ci["valid_boot"], 0)
            self.assertTrue(all(r["cost"] == 5 for r in summarize(policy.evaluate(early))))

    def test_invalid_cutoff_price_and_features(self):
        data = cohort([15, 90]*10)
        for cuts, h in [([10], 1), ([110], 1), ([15], .2), ([], 1)]:
            with self.assertRaises(ValueError):
                fit(data, data, t=10, deadline=100, cutoffs=cuts, h=h, trees=2)
        data[1][0] = np.nan
        with self.assertRaises(ValueError):
            example().evaluate(data)


class PairedTests(unittest.TestCase):
    def test_explicit_bootstrap_reuses_indices_across_methods(self):
        data = example().evaluate(cohort([15, 90, 11, np.inf]*20))
        ci = paired(data, "TimeRich", "Fixed", seed=4, B=519)
        rng = np.random.default_rng(4)
        changes = []
        for _ in range(519):
            ix = rng.choice(80, size=80)
            ratios = [data[name]["cost"][ix].sum()/data[name]["success"][ix].sum()
                      for name in ("TimeRich", "Fixed")]
            changes.append(100*(ratios[0]/ratios[1] - 1))
        np.testing.assert_allclose([ci["low"], ci["high"]], np.percentile(changes, [.25, 99.75]))
        self.assertEqual(ci["valid_boot"], 519)

    def test_undefined_replicates_suppress_limits(self):
        data = example().evaluate(cohort([15, 90]))
        ci = paired(data, "TimeRich", "Fixed", seed=9, B=100)
        self.assertAlmostEqual(ci["pct"], -10)
        self.assertLess(ci["valid_boot"], 100)
        self.assertIsNone(ci["low"])
        self.assertIsNone(ci["high"])


if __name__ == "__main__":
    unittest.main()
