"""Synthetic checks for the native online loop. No MovieLens data required."""
import platform
import tempfile
import unittest

import numpy as np

import online_rank
import stream


def fixture():
    # On zero scores the target at ID 10 has ten lower-ID competitors.
    # A positive at ID 0 masks one of them and creates a hit.
    items = np.zeros((32, 32), np.float32)
    targets = np.full(5, 10, np.int32)
    order = np.arange(32, dtype=np.int32)
    events = np.array([[u, 0, 27, 28, 29, 30] for u in range(5)], np.int32)
    return online_rank.Engine(items, 42, targets, order, .06, "Dirty"), events


def scheduled(engine, events, target, cadence, first, skip):
    """Independent schedule oracle. Advance once per interval even if inferred."""
    result = dict(hit=0, checks=0, rows=0, pairs=0, reused=0, inferred=0, events=0)
    through = 0
    for check, start in enumerate(range(0, len(events), cadence), 1):
        batch = events[start:start+cadence]
        engine.advance(batch)
        result["events"] += len(batch)
        if check < first:
            continue
        if result["events"] <= through:
            result["inferred"] += 1
            continue
        measured = engine.check(target)
        result["checks"] += 1
        for field in ("rows", "pairs", "reused"):
            result[field] += measured[field]
        if measured["passed"]:
            result["hit"] = check
            break
        if skip:
            through = result["events"] + measured["slack"]
    return result


@unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64",
                     "Apple silicon Accelerate required")
class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as path:
            online_rank.build(path)
            stream.build(path)

    def test_skipped_short_tail_is_trained(self):
        for first in (1, 2):
            engine, events = fixture()
            events[:4, 1] = 11
            result = stream.run(engine, events, 4, 2, first, True)
            self.assertEqual((result["hit"], result["events"], result["checks"]), (0, 5, 1))
            self.assertEqual(result["inferred"], 3 - first)
            self.assertEqual(result["rows"], 2 * first)
            # The last event created a hit even though its failed check was inferred.
            self.assertEqual(engine.check(1)["hits"], 1)

    def test_first_unsafe_check(self):
        # After two hits the slack at goal 5 is two. Check 2 is ruled out
        # exactly at that boundary, check 3 can pass after just one more event.
        engine, events = fixture()
        got = stream.run(engine, events, 5, 2, 1, True)
        self.assertEqual((got["hit"], got["checks"], got["inferred"]), (3, 2, 1))
        self.assertEqual(got["events"], 5)
        engine, events = fixture()
        got = stream.run(engine, events, 4, 2, 1, True)
        self.assertEqual((got["hit"], got["events"], got["inferred"]), (2, 4, 0))
        self.assertEqual(engine.check(1)["hits"], 4)

    def test_all_policies_against_stepwise_and_census(self):
        rng = np.random.default_rng(108)
        n, m = 48, 65
        items = rng.normal(0, .2, size=(m, 32)).astype(np.float32)
        targets = rng.integers(m, size=n, dtype=np.int32)
        order = rng.permutation(m).astype(np.int32)
        events = np.empty((113, 6), np.int32)
        for row in events:
            user = rng.integers(n)
            ids = rng.choice(m - 1, 5, replace=False)
            row[0], row[1:] = user, ids + (ids >= targets[user])

        def make(policy):
            return online_rank.Engine(items, 108, targets, order, .06, policy)

        for goal, cadence, first in ((0, 128, 1), (8, 1, 1), (12, 7, 3), (n, 8, 2)):
            truth = scheduled(make("Census"), events, goal, cadence, first, False)
            for policy in online_rank.POLICIES:
                for skip in (False, True):
                    with self.subTest(goal=goal, policy=policy, skip=skip):
                        args = events, goal, cadence, first, skip
                        result = stream.run(make(policy), *args)
                        self.assertEqual(result, scheduled(make(policy), *args))
                        self.assertEqual(result["hit"], truth["hit"])
                        self.assertEqual(result["events"], truth["events"])
                        self.assertEqual(result["checks"] + result["inferred"], truth["checks"])

    def test_bad_input(self):
        engine, events = fixture()
        for args in ((events, 1, 0, 1), (events, 1, 2, 4), (events, 6, 2, 1),
                     (events, 1, 2**31, 1), (events, 2, 2, 0), (events[:0], 1, 1, 1),
                     (events[:, ::-1], 1, 1, 1), (events.astype(np.int64), 1, 1, 1)):
            with self.assertRaises(ValueError):
                stream.run(engine, *args, False)
        events[:4, 1] = 11
        events[-1, 1] = 10
        with self.assertRaises(ValueError):
            stream.run(engine, events, 4, 2, 1, True)
        engine.close()
        with self.assertRaises(RuntimeError):
            stream.run(engine, events, 4, 2, 1, True)


if __name__ == "__main__":
    unittest.main()
