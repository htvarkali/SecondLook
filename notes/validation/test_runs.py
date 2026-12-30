"""Synthetic finite checks. Run with python -B -m unittest -v test_runs.py."""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from random import Random
from unittest import TestCase

from runs import Support, certificate_bounds


def subsets(items):
    seq = list(items)
    for k in range(len(seq) + 1):
        yield from combinations(seq, k)


def masks(model):
    for subset in subsets(model.grid[1:-1]):
        yield (0, *subset, model.grid[-1])


def play(model, schedule, cells):
    # Simulate each path until detection or exhaustion on the jointly
    # favorable completion. Never use the formulas in the solver.
    visits = steps = detections = 0
    for i, h in enumerate(model.hits):
        for t in schedule:
            visits += 1
            if h is not None and t >= h and (i, t) not in cells:
                detections += 1
                break
        steps += t
    return model.a * steps + model.v * visits, detections


def gap(model, schedule, cells):
    cost, hits = play(model, schedule, cells)
    price, success = play(model, model.s, cells)
    return cost - Fraction(price, success) * hits


def local(model, cells):
    # Independently check every isolated run identity.
    for l, r, z, base, slope in model.tests():
        schedule = set(model.s) - set(model.s[l : r + 1])
        if z is not None:
            schedule.add(z)
        m = sum(model.hits[i] == model.s[r] for i, t in cells)
        yield gap(model, sorted(schedule), cells), base + slope * m


def all_immediate(model):
    return {(i, model.succ[h]) for i, h in enumerate(model.hits) if h in model.s[1:-1]}


def check_case(model, cells):
    for simulated, predicted in local(model, cells):
        if simulated != predicted:
            raise AssertionError((model.grid, model.hits, cells, simulated, predicted))
    actual = min(gap(model, m, cells) for m in masks(model))
    ok, bad = model.certify(cells)
    if ok != (actual >= 0) or (not ok and gap(model, bad, cells) >= 0):
        raise AssertionError((model.grid, model.hits, cells, actual, ok, bad))
    return ok


class TestRuns(TestCase):
    def test_strict_single_deletion_failure(self):
        model = Support(range(4), [1, 2], 1, 4)
        cells = {(0, 2)}
        masks_to_try = [model.s, (0, 2, 3), (0, 1, 3), (0, 3)]
        self.assertEqual(
            [play(model, m, cells) for m in masks_to_try], [(23, 2), (25, 2), (24, 2), (22, 2)]
        )
        self.assertFalse(check_case(model, cells))
        self.assertIsNone(model.minimum_immediate(cells))
        self.assertEqual(model.singleton_lower(cells), 1)

    def test_both_insertions_required(self):
        cases = [
            (Support((0, 1, 2, 3, 5), (1, 2), 2, 7), {(0, 2)}, (0, 3, 5)),
            (Support((0, 2, 3, 6, 8), (2, 3, 3), 1, 5), {(0, 3)}, (0, 3, 6, 8)),
        ]
        for model, cells, only_winner in cases:
            better = [m for m in masks(model) if gap(model, m, cells) < 0]
            self.assertEqual(better, [only_winner])
            self.assertEqual(gap(model, only_winner, cells), -1)
            self.assertFalse(check_case(model, cells))

    def test_later_misses_break_the_run_criterion(self):
        model = Support(range(5), [1, 2, 3], 1, 5)
        cells = {(0, 2), (0, 3), (1, 3), (1, 4)}
        for l in range(1, 4):
            for r in range(l, 4):
                self.assertGreater(gap(model, model.s[:l] + model.s[r + 1 :], cells), 0)
        self.assertEqual(play(model, model.s, cells), (51, 3))
        self.assertEqual(play(model, (0, 2, 4), cells), (50, 3))
        with self.assertRaises(ValueError):
            model.certify(cells)

    def test_tiny_exhaustion(self):
        for grid in (range(4), (0, 1, 3, 5), (0, 2, 3, 9)):
            for hits in combinations_with_replacement([*grid, None], 3):
                if hits == (None, None, None):
                    continue
                for a, v in ((1, 1), (2, 1), (1, 4), (2, 7)):
                    model = Support(grid, hits, a, v)
                    pool = all_immediate(model)
                    expected = None
                    for chosen in subsets(pool):
                        if check_case(model, set(chosen)) and expected is None:
                            expected = len(chosen)
                    witness = model.minimum_immediate(pool)
                    self.assertEqual(expected, None if witness is None else len(witness))
                    if witness is not None:
                        self.assertTrue(model.certify(witness)[0])

    def test_irregular_grids_and_partial_pools(self):
        rng = Random(17026)
        for _ in range(500):
            grid = (0, *sorted(rng.sample(range(1, 31), rng.randrange(2, 9))))
            hits = [rng.choice(grid), *rng.choices([*grid, None], k=rng.randrange(1, 8))]
            model = Support(grid, hits, rng.randrange(1, 5), rng.randrange(1, 25))
            pool = {cell for cell in sorted(all_immediate(model)) if rng.randrange(3)}
            check_case(model, pool)
            cert = model.minimum_immediate(pool)
            self.assertEqual(cert is not None, model.certify(pool)[0])
            if cert is not None:
                self.assertTrue(cert <= pool)
                self.assertTrue(model.certify(cert)[0])
                for cell in cert:
                    self.assertFalse(model.certify(cert - {cell})[0])

    def test_prefix_lower_bound(self):
        rng = Random(30890)
        for _ in range(160):
            grid = (0, *sorted(rng.sample(range(1, 15), rng.randrange(2, 6))))
            hits = [rng.choice(grid[1:-1]), *rng.choices([*grid, None], k=3)]
            model = Support(grid, hits, 1, rng.randrange(1, 20))
            possible = [(i, t) for i, h in enumerate(hits) if h is not None for t in grid if t > h]
            pool = {cell for cell in possible if rng.randrange(3)}
            singleton = [tuple(s for s in model.s if s != t) for t in model.s[1:-1]]
            exact = next(
                (len(z) for z in subsets(pool) if all(gap(model, m, z) >= 0 for m in singleton)),
                None,
            )
            self.assertEqual(model.singleton_lower(pool), exact)
            upper = model.minimum_immediate(pool)
            if upper is not None:
                self.assertLessEqual(exact, len(upper))

    def test_monotone_hull_against_all_runs(self):
        # Compare every critical inequality with direct minimization over l.
        # A tie in the intercept goes to the rightmost predecessor.
        rng = Random(98172)
        for ix in range(1500):
            grid = [0] + sorted(rng.sample(range(1, 180), rng.randrange(1, 25)))
            hits = [rng.choice(grid), *rng.choices([*grid, None], k=rng.randrange(1, 55))]
            a = Fraction(rng.randrange(1, 50), rng.randrange(1, 7))
            v = Fraction(rng.randrange(1, 100), rng.randrange(1, 7))
            if ix % 50 == 0:
                a *= 10**55
                v *= 10**55 + 1
            model = Support(grid, hits, a, v)
            expected = {}
            for l, r, z, c, d in model.tests():
                key = r, z
                if key in expected:
                    self.assertEqual(d, expected[key][2])
                if key not in expected or (c, -l) < expected[key][:2]:
                    expected[key] = c, -l, d
            fast = {(r, z): (c, -l, d) for l, r, z, c, d in model.critical_tests()}
            self.assertEqual(fast, expected)
            self.assertLessEqual(len(fast), 3 * (len(model.s) - 2))

    def test_certificate_bounds(self):
        self.assertEqual(certificate_bounds([0, 1, 2, 3], [1, 2], 1, 2, [(0, 2)]), (1, {(0, 2)}))
        self.assertEqual(certificate_bounds([0, 1, 2, 3], [1, 2], 1, 4, [(0, 2)]), (1, None))
        self.assertEqual(certificate_bounds([0, 1, 2, 3], [1, 2], 1, 4, []), (None, None))
        self.assertEqual(certificate_bounds([0, 1], [1], 1, 1, []), (0, set()))

    def test_grid_and_cell_checks(self):
        model = Support((0, 1, 3, 5), [1, 3, None], Fraction(1, 2), Fraction(2, 3))
        self.assertFalse(check_case(model, {(1, 5)}))
        for bad in ([(1, 1)], [(0, 5)], [(2, 5)], [(5, 1)], [(0, 2)]):
            with self.assertRaises(ValueError):
                model.certify(bad)
        with self.assertRaises(ValueError):
            Support((0, 5), [None])

    def test_blocks_with_adjacent_gaps(self):
        """Claude's adversarial example. Directly sum isolated residuals on all 512 masks."""
        model = Support(range(11), (2, 2, 4, 6, 6, 8, None), 1, 5)
        cells = {(0, 4), (2, 6), (3, 8), (5, 10)}
        check_case(model, cells)
        for schedule in masks(model):
            total = 0
            used = set()
            block = []
            for t in model.s[1:-1]:
                if t in schedule:
                    continue
                block.append(t)
                # With at most one optional point per gap, each mask is canonical.
                insertion = None
                if t + 1 in schedule:
                    insertion = t + 1
                elif t + 2 not in schedule:
                    continue
                elif t + 3 in schedule:
                    insertion = t + 3
                single = set(model.s).difference(block)
                if insertion is not None:
                    self.assertNotIn(insertion, used)
                    used.add(insertion)
                    single.add(insertion)
                total += gap(model, sorted(single), cells)
                block = []
            self.assertFalse(block)
            self.assertGreaterEqual(gap(model, schedule, cells), total)
