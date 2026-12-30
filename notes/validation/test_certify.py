"""Independent small-instance checks for the unrestricted algorithms."""

from itertools import combinations, product
from random import Random
from unittest import TestCase

from certify import Problem, discover, minimum
from prefix import acquire, greedy, offline


def subsets(items):
    items = tuple(items)
    for n in range(len(items) + 1):
        for choice in combinations(items, n):
            yield frozenset(choice)


def schedules(p):
    for sub in subsets(p.grid[1:-1]):
        yield (0, *sorted(sub), p.grid[-1])


def direct(p, a, negative):
    work = solves = 0
    for i, h in enumerate(p.hits):
        for t in a:
            work += p.check
            if h is not None and h <= t and (i, t) not in negative:
                solves += 1
                break
        work += t * p.update
    return work, solves


def oracle(p, negative):
    work, solves = direct(p, p.support, negative)
    assert (work, solves) == (p.work, p.solves)

    def score(a):
        w, s = direct(p, a, negative)
        return w * solves - work * s, a

    return min(map(score, schedules(p)))


def brute_prefix(p, cells, negative, setup):
    options = [[0] + [t for i, t in cells if i == row] for row in range(len(p.hits))]
    for endpoints in product(*options):
        chosen = [(i, t) for i, t in cells if t <= endpoints[i]]
        if oracle(p, negative.intersection(chosen))[0] == 0:
            yield (
                len(chosen) * p.check
                + sum(setup + p.update * (t - p.hits[i]) for i, t in enumerate(endpoints) if t)
            )


class ExactTests(TestCase):
    def check_instance(self, p, actual, setup):
        cells = [(i, t) for i, h in enumerate(p.hits) if h is not None for t in p.grid if t > h]
        sufficient = []
        for neg in subsets(actual):
            expected = oracle(p, neg)
            self.assertEqual(expected, p.separate(neg)[:2])
            if expected[0] == 0:
                sufficient.append(neg)
        witness, clauses, best = minimum(p, actual)
        self.assertEqual(
            None if witness is None else len(witness), min(map(len, sufficient), default=None)
        )
        self.assertTrue(all(s & c for s in sufficient for c in clauses))
        if witness is None:
            self.assertLess(oracle(p, actual)[0], 0)
            w, s = direct(p, best.schedule, actual)
            self.assertLess(w * p.solves, s * p.work)
        else:
            self.assertIn(witness, sufficient)

        answers = set()

        def miss(i, t):
            self.assertNotIn((i, t), answers)
            self.assertIn((i, t), cells)
            answers.add((i, t))
            return (i, t) in actual

        found, batches, _ = discover(p, miss)
        self.assertEqual(bool(sufficient), found is not None)
        if found is not None:
            self.assertIn(found, sufficient)
            self.assertLessEqual(len(batches), len(witness))
        answers.clear()
        result = acquire(p, miss, setup)
        last = dict(result.endpoints)
        self.assertEqual(answers, {(i, t) for i, t in cells if t <= last.get(i, 0)})
        self.assertEqual(result.certified, bool(sufficient))
        cost, endpoints = offline(p, actual, setup)
        self.assertEqual(cost, min(brute_prefix(p, cells, actual, setup), default=None))
        paid = answers.copy()
        answers.clear()
        greedy_cost, bought = greedy(p, miss, setup)
        self.assertEqual(greedy_cost is not None, bool(sufficient))
        if sufficient:
            self.assertGreaterEqual(greedy_cost, cost)
            self.assertEqual(answers, {(i, t) for i, t in cells if t <= dict(bought).get(i, 0)})
            self.assertEqual(oracle(p, answers & actual)[0], 0)
            self.assertEqual(oracle(p, paid & actual)[0], 0)
            offline_bits = {c for c in actual if c[1] <= dict(endpoints).get(c[0], 0)}
            self.assertEqual(oracle(p, offline_bits)[0], 0)
            self.assertLessEqual(result.dual, cost)
            self.assertLessEqual(cost, result.cost)
            self.assertLessEqual(result.cost, result.width * result.dual)

    def test_random(self):
        rng = Random(186174)
        count = 0
        while count < 500:
            grid = (0, *sorted(rng.sample(range(1, 13), rng.randint(1, 5))))
            hits = [rng.choice((*grid, None)) for _ in range(rng.randint(1, 5))]
            cells = [(i, t) for i, h in enumerate(hits) if h is not None for t in grid if t > h]
            if not (set(hits) - {None}) or len(cells) > 9:
                continue
            p = Problem(grid, hits, rng.randint(1, 3), rng.randint(1, 15))
            actual = {c for c in cells if rng.randrange(4) != 0}
            self.check_instance(p, actual, rng.randint(0, 40))
            count += 1

    def test_all_completions_small(self):
        grid = (0, 1, 2, 3)
        for hits in [(1, 2), (1, 1), (1, None), (0, 1), (1, 3)]:
            p = Problem(grid, hits, 1, 4)
            cells = {(i, t) for i, h in enumerate(hits) if h is not None for t in grid if t > h}
            for known in subsets(cells):
                brute = min(oracle(p, known | more) for more in subsets(cells - known))
                self.assertEqual(brute, p.separate(known)[:2])

    def test_width_lower_bound(self):
        for w in range(1, 25):
            p = Problem([0, 1, 2], [1] * w + [2] * (w + 1), 1, 1)
            sole_miss = {(w - 1, 2)}
            result = acquire(p, lambda i, t, cells=sole_miss: (i, t) in cells, setup=7)
            self.assertTrue(result.certified)
            self.assertEqual((result.width, result.cost), (w, 9 * w))
            self.assertEqual(offline(p, sole_miss, setup=7)[0], 9)

    def test_invalid(self):
        for grid, hits in [((0, 1), [None]), ((1, 2), [1]), ((0, 2), [1]), ((0, 0), [0])]:
            with self.assertRaises(ValueError):
                Problem(grid, hits, 1, 1)
        p = Problem([0, 1, 2], [1, None], 1, 4)
        for bad in [(1, 2), (-1, 2), (0, 1), (0, 3)]:
            with self.assertRaises(ValueError):
                p.separate([bad])
