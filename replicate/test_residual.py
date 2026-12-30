"""CPU-only replication tests using invented bit strings and times."""

import json
import unittest
from collections import Counter
from itertools import permutations

import numpy as np

import read_audit as checked
import run_residual as live
import replay_residual as replay


def toy():
    policies = live.policies()
    ones = np.ones(6000, dtype=np.uint8)
    rows = []
    for t, s, a in live.roster():
        stop = checked.RULES[t][0]
        p = None
        if a != "full":
            r = policies[t][a]
            draw = int(np.random.default_rng(s + 700000).integers(2**32))
            p = r["other" if draw < r["other_ticks"] else "safe"]
        stages = checked._stages(p, checked.RULES[t][1], ones)
        check = dict(step=stop, count=6000, images=6000, stages=stages, bits="ff" * 750)
        wall = {"full": 100, "joint": 90, "fixed": 94, "pair": 95, "flexible": 93, "adaptive": 92}[
            a
        ]
        rows.append(
            dict(
                model="residual",
                task=t,
                seed=s,
                arm=a,
                wall_ns=wall,
                audit_ns=5,
                checks=[check],
                stop=stop,
                solved=True,
                final_correct=6000,
                final_bits="ff" * 750,
                secondary=200,
                weights="23" * 32,
                images=6000,
            )
        )
    return rows, policies


class Replication(unittest.TestCase):
    def test_order(self):
        rows = list(live.roster())
        self.assertEqual(rows, [(t, s, a) for t, s, order in replay.roster() for a in order])
        self.assertEqual(len(set(rows)), 432)
        for t in live.TASKS:
            order = [a for task, s, a in rows if task == t]
            for i in range(0, len(order), 36):
                square = [order[j : j + 6] for j in range(i, i + 36, 6)]
                self.assertTrue(all(set(c) == set(live.ARMS) for c in zip(*square)))
                pairs = Counter((a, b) for row in square for a, b in zip(row, row[1:]))
                self.assertEqual(pairs, Counter(permutations(live.ARMS, 2)))
        self.assertFalse({s for _, s, _ in rows} & {s for _, _, s, _ in live.study.roster()})

    def test_all_gates_and_replay(self):
        groups, integrity = replay.audit(*toy())
        self.assertTrue(integrity["passed"])
        self.assertFalse(integrity["first_hit_misses"])
        data = replay.analyze(groups, integrity)
        json.dumps(data, allow_nan=False)
        self.assertTrue(data["primary"] and data["added"])
        self.assertIn("10.000", replay.render(data))
        for r in groups["tiny200"]["flexible"]:
            r["wall_ns"] = 89
        failed = replay.analyze(groups, integrity)
        self.assertTrue(failed["primary"])
        self.assertFalse(failed["added"])
        groups["noisy100"]["joint"][0]["secondary"] += 1
        self.assertFalse(replay.analyze(groups, integrity)["primary"])

    def test_corrupt(self):
        rows, policies = toy()
        with self.assertRaises(ValueError):
            replay.audit(rows[:-1], policies)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            replay.audit(rows, policies)
        rows[0], rows[1] = rows[1], rows[0]
        rows[0]["checks"][0]["stages"][0] -= 1
        with self.assertRaises(ValueError):
            replay.audit(rows, policies)
        rows[0]["checks"][0]["stages"][0] += 1
        rows[0]["weights"] = "00" * 32
        groups, integrity = replay.audit(rows, policies)
        self.assertFalse(integrity["passed"])
        self.assertFalse(replay.analyze(groups, integrity)["primary"])

    def test_pair(self):
        for t, r in live.policies().items():
            first, upper, last = live.study.sync.PARAMS[t][-3:]
            table = r["pair"]["safe"]
            self.assertEqual(table[0], [5])
            self.assertEqual(table[5][first : first + 2], [-1, 8])
            self.assertEqual(table[5][upper : upper + 2], [8, 0])
            self.assertEqual(table[8][last : last + 2], [-1, 0])
            for key in ("safe", "other"):
                f = r["flexible"][key]
                self.assertEqual(f[0], [5])
                for i, row in enumerate(f):
                    self.assertLessEqual(len({x for x in row if x > 0}), 1)
