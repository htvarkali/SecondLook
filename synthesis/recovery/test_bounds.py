"""Offline checks of the late-start bounds."""

from itertools import product
import unittest

import bounds


def enumerate_extremes(starts, horizon, skip, price, share):
    """Time per hit over every binary continuation of every missed start."""
    options = []
    for checks, solved in starts:
        removed = share * price * skip
        if not solved or checks > skip:
            options.append([(price * checks - removed, int(solved))])
            continue
        paths = []
        for later in product((0, 1), repeat=horizon - skip):
            hit = 1 in later
            last = skip + later.index(1) + 1 if hit else horizon
            paths.append((price * last - removed, int(hit)))
        options.append(paths)
    values = []
    for choice in product(*options):
        hits = sum(h for _, h in choice)
        if hits:
            values.append(sum(t for t, _ in choice) / hits)
    return min(values), max(values)


class BoundTests(unittest.TestCase):
    def test_extremes_match_enumeration(self):
        starts = [(1, True), (2, True), (4, True), (5, False), (5, True)]
        horizon, price = 5, 10.0
        for skip in range(horizon):
            for share in (0.0, 0.4, 1.0):
                _, best, worst = bounds.extremes(starts, horizon, skip)
                base = sum(price * n for n, _ in starts)
                got = [
                    (base + price * (extra - share * skip * len(starts))) / hits
                    for extra, hits in (best, worst)
                ]
                for a, b in zip(got, enumerate_extremes(starts, horizon, skip, price, share)):
                    self.assertAlmostEqual(a, b)

    def test_missed_starts_pay_for_recovery(self):
        # Per hit times and break-even shares against explicit paths, with first hits missed.
        plain = [(1, True), (2, True), (4, True), (5, False), (5, True)]
        horizon, price, skip = 5, 10.0, 2
        starts = [(n, solved, price * n, 0.8 * price * n) for n, solved in plain]
        missed, best, worst = bounds.extremes(starts, horizon, skip)
        self.assertEqual((missed, best, worst), (2, (3, 4), (7, 2)))
        two_looks = sum(s[3] for s in starts) / 4
        for side, (extra, hits) in enumerate((best, worst)):
            for share in (0.2, 0.7, 1.0):
                got = bounds.per_hit(starts, price, skip, share * price, extra, hits)
                want = enumerate_extremes(plain, horizon, skip, price, share)[side]
                self.assertAlmostEqual(1000 * got, want)
            share = bounds.break_even(starts, price, skip, extra, hits)
            self.assertAlmostEqual(
                enumerate_extremes(plain, horizon, skip, price, share)[side], two_looks
            )

    def test_prices_are_not_separately_identified(self):
        first, fixed, step, check = 140, 500.0, 4.0, 40.0
        for shift in (-10.0, 25.0):
            moved_step = step - shift / 10
            moved_check = check + shift
            moved_fixed = fixed + shift * (first - 10) / 10
            for n in range(1, 12):
                updates = first + 10 * (n - 1)
                self.assertAlmostEqual(
                    fixed + step * updates + check * n,
                    moved_fixed + moved_step * updates + moved_check * n,
                )

    def test_archived_values(self):
        for task, skip, needed_ms, later in (
            ("noisy100", 2, 77.9, 39.1),
            ("tiny200", 4, 79.2, 22.0),
        ):
            starts, horizon = bounds.load(task)
            missed, best, worst = bounds.extremes(starts, horizon, skip)
            self.assertEqual(missed, 0)
            self.assertEqual(best, worst)
            self.assertGreater(bounds.extremes(starts, horizon, skip + 1)[0], 0)
            price = bounds.interval_price(starts)
            share = bounds.break_even(starts, price, skip, *best)
            self.assertEqual(round(share * price, 1), needed_ms)
            sigma = bounds.saving(starts, price, skip, 1.0, *best) / 100
            self.assertEqual(round(6 / sigma, 1), later)

    def test_published_table(self):
        text = (bounds.Path(__file__).parent / "README.md").read_text(encoding="utf-8")
        self.assertIn(bounds.table(), text)
        self.assertIn(bounds.cost_table(), text)
        self.assertIn(bounds.startup_table(), text)
        self.assertIn(bounds.time_table(), text)
        self.assertIn(bounds.overhead_table(), text)

    def test_refit_matches_a_grid_search(self):
        # Grids of checks, check price, true startup and step: interior and both boundaries.
        for startup, step in ((300.0, 4.0), (-200.0, 6.0), (900.0, -1.0)):
            starts = [(n, True, startup + step * (90 + 10 * n) + 20.0 * n, 0.0) for n in (2, 3, 7, 9)]
            a, t = bounds.refit(starts, 15, 20.0)
            self.assertGreaterEqual(min(a, t), 0)
            best = bounds.rmse(starts, 15, a, t, 20.0)
            for i in range(201):
                for j in range(121):
                    self.assertLessEqual(best, bounds.rmse(starts, 15, 10.0 * i, 0.1 * j, 20.0) + 1e-9)

    def test_floor_is_where_startup_reaches_zero(self):
        for task in bounds.TASKS:
            starts, horizon = bounds.load(task)
            offset, price = bounds.line(starts)
            lag = bounds.first_update(horizon) - 10
            floor = price * bounds.share_floor(starts, horizon)
            self.assertAlmostEqual(offset - lag * (price - floor) / 10, 0)

    def test_startup_constraint_reverses_tiny(self):
        expected = {"noisy100": (140, 49.46, 139.66, 139.66), "tiny200": (100, 94.48, 189.73, 193.78)}
        for task, (first, floor, free, fixed) in expected.items():
            starts, horizon = bounds.load(task)
            offset, price = bounds.line(starts)
            check = bounds.modelled_check(task)
            self.assertEqual(bounds.first_update(horizon), first)
            self.assertEqual(round(price * bounds.share_floor(starts, horizon), 2), floor)
            line_a = offset - (first - 10) * price / 10
            self.assertEqual(round(bounds.rmse(starts, horizon, line_a, price / 10, 0), 2), free)
            a, step = bounds.refit(starts, horizon, check)
            self.assertEqual(round(bounds.rmse(starts, horizon, a, step, check), 2), fixed)
        starts, horizon = bounds.load("tiny200")
        offset, price = bounds.line(starts)
        check = bounds.modelled_check("tiny200")
        self.assertEqual(round(offset - 90 * (price - check) / 10), -329)
        a, step = bounds.refit(starts, horizon, check)
        self.assertEqual((a, round(step, 3)), (0.0, 3.644))
        _, best, worst = bounds.extremes(starts, horizon, 4)
        two_looks = sum(s[3] for s in starts) / best[1] / 1000
        held = price * bounds.share_floor(starts, horizon)
        self.assertLess(bounds.per_hit(starts, price, 4, held, *worst), two_looks)
        self.assertGreater(bounds.per_hit(starts, 10 * step + check, 4, check, *best), two_looks)

    def test_fit_recovers_costs_and_cannot_see_fixed_overhead(self):
        per_image, per_read, setup = 0.01, 1.5, 4.0
        for overhead in (0.0, 30.0):
            rows = []
            for seed, checks in enumerate((3, 5, 8, 11)):
                for arm, images, reads in (("a", 2560, 1), ("b", 3000, 2), ("c", 5000, 3)):
                    full = checks * (overhead + 6000 * per_image + per_read)
                    screen = checks * (overhead + images * per_image + reads * per_read) + setup
                    x = (checks * (6000 - images), -checks * (reads - 1), -1)
                    rows.append((seed, arm, x, full - screen))
            for got, want in zip(bounds.fit(rows, (0, 1, 2)), (per_image, per_read, setup)):
                self.assertAlmostEqual(got, want)

    def test_model_based_savings(self):
        for task, low, high, later in (("noisy100", 9.5, 9.9, 60), ("tiny200", 14.4, 14.5, 41)):
            starts, horizon = bounds.load(task)
            skip = {"noisy100": 2, "tiny200": 4}[task]
            wall = sum(s[2] for s in starts)
            rows = bounds.contrasts(task)
            values = [bounds.variable_cost(rows, m) for m in bounds.MODELS.values()]
            saved = [100 * 36 * skip * v / wall for v in values]
            self.assertEqual((round(min(saved), 1), round(max(saved), 1)), (low, high))
            self.assertGreater(600 / max(saved), later)
            self.assertLess(100 * (1 - sum(s[3] for s in starts) / wall) - max(saved), 6)
            self.assertLess(max(saved), 100 * (1 - sum(s[3] for s in starts) / wall))


if __name__ == "__main__":
    unittest.main()
