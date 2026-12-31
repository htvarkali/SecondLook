"""Offline checks of the forecast rule."""

import random
import unittest

import forecast as f


def fake(prices, starts, rng, noise=0.0):
    """Source rows from known (c per 1,000 images, r, A, intercept, slope)."""
    c, r, setup, base, slope = prices
    out = []
    for _ in range(starts):
        checks = rng.randint(2, 12)
        rows = []
        for _ in range(3):
            unscored, reads = rng.randint(0, 3440 * checks), rng.randint(0, checks)
            saved = c * unscored / 1000 - r * reads - setup + rng.gauss(0, noise)
            rows.append(((unscored / 1000, -reads, -1), saved))
        out.append(((checks, base + slope * checks), rows))
    return out


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = f.cells()

    def test_known_prices_are_recovered(self):
        want = (14.0, 6.0, 20.0, 400.0, 120.0)
        for a, b in zip(f.prices(fake(want, 10, random.Random(3))), want):
            self.assertAlmostEqual(a, b, places=6)

    def test_nonnegative_fit_beats_a_grid(self):
        rng = random.Random(5)
        for truth in ((2.0, -1.0), (-1.0, 3.0), (1.5, 0.5), (-1.0, -1.0)):
            xs = [(rng.uniform(0, 3), rng.uniform(0, 3)) for _ in range(12)]
            ys = [sum(a * b for a, b in zip(truth, x)) + rng.gauss(0, 0.3) for x in xs]
            error = lambda b: sum((y - b[0] * x[0] - b[1] * x[1]) ** 2 for x, y in zip(xs, ys))
            got = f.nonnegative_fit(xs, ys)
            self.assertGreaterEqual(min(got), 0)
            for i in range(81):
                for j in range(81):
                    self.assertLessEqual(error(got), error((i / 20, j / 20)) + 1e-9)

    def test_decision_follows_the_sign_and_abstains(self):
        rng = random.Random(7)
        rows = fake((14.0, 6.0, 20.0, 400.0, 120.0), 20, rng, noise=5.0)
        many, none = [(20000, 3, 9)] * 30, [(0, 3, 9)] * 30
        near = [(int((6 * 3 + 20) / 14 * 1000), 3, 9)] * 30
        calls = [f.decide(f.forecast(rows, t, [-0.03, 0.02, 0.01], draws=400)["range"]) for t in (many, none, near)]
        self.assertEqual(calls, ["saves", "loses", "abstain"])
        self.assertEqual(f.decide((5.0, 9.0), in_domain=False), "abstain")

    def test_target_durations_are_never_read(self):
        row = next(iter(f.cell("replicate", "tiny200", "residual").values()))["pair"]
        hidden = {k: row[k] for k in ("checks",)}
        self.assertEqual(f.counts(hidden), f.counts(row))

    def test_criteria_and_calls(self):
        got = f.criteria(self.results)
        self.assertEqual((got["decided"], got["wrong"], got["passed"]), (10, 0, True))
        self.assertEqual(got["outside"], {"readcost": 1, "replicate": 0})
        self.assertEqual({r["call"] for r in self.results if r["study"] != "replicate"}, {"abstain"})
        by = {(r["study"], r["model"], r["task"], r["arm"]): r["recorded"] for r in self.results}
        self.assertEqual(round(by["readcost", "plain", "noisy100", "joint"], 2), -14.52)
        self.assertEqual(round(by["replicate", "residual", "tiny200", "joint"], 2), 21.78)

    def test_declared_failures_are_counted(self):
        r = dict(known=True, study="replicate", call="saves", recorded=-1.0, range=(1.0, 2.0))
        self.assertEqual(f.criteria([r])["wrong"], 1)
        self.assertFalse(f.criteria([r])["passed"])
        self.assertFalse(f.criteria([dict(r, call="abstain", recorded=1.5)])["passed"])

    def test_late_start_from_the_earlier_session(self):
        self.assertEqual(f.transferred_skip("noisy100"), (5, 7, 32))
        self.assertEqual(f.transferred_skip("tiny200"), (6, 3, 17))

    def test_published_tables(self):
        text = (f.ROOT / "synthesis/predict/README.md").read_text(encoding="utf-8")
        pilot, tally = f.pilot_table()
        self.assertEqual(tally, {"missed": 10, "covered misses": 7, "wide": 12})
        for block in (f.table(self.results), pilot, f.carried(self.results), f.need_table()):
            self.assertIn(block, text)


if __name__ == "__main__":
    unittest.main()
