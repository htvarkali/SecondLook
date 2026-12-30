"""CPU-only tests using invented bit strings and times."""

import json
import unittest
from collections import Counter
from itertools import pairwise, permutations

import census
import numpy as np
import packed
import power
import read_audit as checked
import replay_plain as replay
import run_plain as live
import torch
from scipy.stats import hypergeom


def toy():
    policies = live.policies()
    ones = np.ones(6000, dtype=np.uint8)
    rows = []
    for t, s, a in live.roster():
        stop = checked.RULES[t][0]
        p = None
        if a == "fixed":
            r = policies[t][a]
            draw = int(np.random.default_rng(s + 700000).integers(2**32))
            p = r["other" if draw < r["other_ticks"] else "safe"]
        stages = checked._stages(p, checked.RULES[t][1], ones)
        if a in ("fresh", "history"):
            stages = [3584, 6000]
        check = {"step": stop, "count": 6000, "images": 6000, "stages": stages, "bits": "ff" * 750}
        wall = {"full": 100, "packed": 85, "history": 70}.get(a, 79)
        rows.append(
            {
                "model": "plain",
                "task": t,
                "seed": s,
                "arm": a,
                "wall_ns": wall,
                "audit_ns": 5,
                "checks": [check],
                "stop": stop,
                "solved": True,
                "final_correct": 6000,
                "final_bits": "ff" * 750,
                "secondary": 200,
                "weights": "23" * 32,
                "images": 6000,
            }
        )
    return rows, policies


class Plain(unittest.TestCase):
    def test_order(self):
        rows = list(live.roster())
        self.assertEqual(rows, [(t, s, a) for t, s, order in replay.roster() for a in order])
        self.assertEqual(len(set(rows)), 432)
        for t in live.TASKS:
            order = [a for task, s, a in rows if task == t]
            for i in range(0, len(order), 36):
                square = [order[j : j + 6] for j in range(i, i + 36, 6)]
                self.assertTrue(all(set(c) == set(live.ARMS) for c in zip(*square)))
                pairs = Counter((a, b) for row in square for a, b in pairwise(row))
                self.assertEqual(pairs, Counter(permutations(live.ARMS, 2)))
        self.assertFalse({s for _, s, _ in rows} & {s for _, _, s, _ in live.study.roster()})

    def test_gates_and_conflicts(self):
        rows, choices = toy()
        out = replay.analyze(*replay.audit(rows, choices))
        self.assertTrue(out["primary"] and out["added"])
        json.dumps(out, allow_nan=False)
        for r in rows:
            if r["arm"] == "history":
                r["wall_ns"] = 88
        out = replay.analyze(*replay.audit(rows, choices))
        self.assertTrue(out["primary"])
        self.assertFalse(out["added"])
        rows[0]["weights"] = "35" * 32
        self.assertFalse(replay.audit(rows, choices)[1]["passed"])
        rows[1]["checks"][0]["count"] -= 1
        with self.assertRaises(ValueError):
            replay.audit(rows, choices)
        with self.assertRaises(ValueError):
            replay.audit(rows[:-1], choices)

    def test_boundaries(self):
        for t in live.TASKS:
            _, target, original, *_ = checked.RULES[t]
            first, cuts = census.limits(target)
            self.assertEqual(first, original)
            need = np.arange(target, -1, -1)
            x = np.array(cuts)
            self.assertTrue(np.all(hypergeom.cdf(x, 6000 - target, need, 3584 - target) <= 0.01))
            self.assertTrue(np.all(hypergeom.cdf(x + 1, 6000 - target, need, 3584 - target) > 0.01))
        self.assertEqual(census.cutoff(100, 1, 99), 0)
        self.assertEqual(census.cutoff(100, 0, 99), -1)

    def test_history(self):
        rows, _ = toy()
        r = next(x for x in rows if x["arm"] == "history" and x["task"] == "noisy100")
        rng = np.random.default_rng(r["seed"] + 600000)
        first = rng.permutation(6000)
        prev = first[:160]
        second = census.arrange(rng.permutation(6000), prev, 486)
        self.assertEqual(len(set(second)), 6000)
        np.testing.assert_array_equal(second[:160], prev)
        correct = np.zeros(6000, dtype=np.uint8)
        correct[second[:486]] = 1

        def pack(a):
            return np.packbits(a).tobytes().hex()

        r.update(
            images=9584,
            stop=150,
            final_bits=pack(correct),
            final_correct=486,
            checks=[
                {
                    "step": 140,
                    "images": 3584,
                    "count": 160,
                    "stages": [160],
                    "bits": pack(np.arange(3584) < 160),
                },
                {
                    "step": 150,
                    "images": 6000,
                    "count": 486,
                    "stages": [486, 486],
                    "bits": pack(correct[second]),
                },
            ],
        )
        _, _, points = replay.verify(r, "noisy100", r["seed"], "history", None)
        np.testing.assert_array_equal(points[150][0], second)
        r["checks"][0].update(count=266, stages=[266], bits=pack(np.arange(3584) < 266))
        with self.assertRaises(ValueError):
            replay.verify(r, "noisy100", r["seed"], "history", None)

    def test_packed_cpu(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)

            def net():
                return torch.nn.Sequential(
                    torch.nn.Linear(9, 16), torch.nn.ReLU(), torch.nn.Linear(16, 5)
                )

            packed.assert_parity(net(), net(), torch.rand(192, 9), torch.arange(192) % 5, 3)

    def test_no_hits(self):
        groups, info = replay.audit(*toy())
        for row in groups["tiny200"]["full"]:
            row["solved"] = False
        result = replay.analyze(groups, info)
        self.assertFalse(result["primary"] or result["added"])
        self.assertIsNone(
            result["cells"]["tiny200"]["comparisons"]["packed vs full"]["savings_pct"]
        )

    def test_power_and_all_order_criterion(self):
        # Enumerate all possible residual counts and all sample counts for small panels.
        for n, t, l in ((20, 5, 14), (25, 7, 19), (32, 10, 28), (24, 8, 16)):
            for g in range(1, t + 1):
                for j in range(t - g + 1):
                    survives = False
                    for r in range(max(0, j - t), j + 1):
                        cutoff = census.cutoff(n - t, g + r, l - t)
                        for x in range(max(0, r - (n - l)), min(r, l - t) + 1):
                            survives |= x > cutoff
                    self.assertEqual(power.guaranteed(n, t, l, g, j), not survives)
        for t in (486, 117):
            self.assertTrue(power.guaranteed(6000, t, 3584, 6, 0))
            u, h = power.power(t, t - 6, t - 6, t - 6)
            self.assertAlmostEqual(h, 1.0)
            self.assertLess(u, 0.1)
            u, h = power.power(t, t, t - 5, t - 6)
            self.assertLessEqual(max(u, h), 0.01)
