"""Synthetic checks. No archive reads and no optimizer runs."""

import unittest
from collections import Counter

import numpy as np
import torch

import audit
import live


class Checks(unittest.TestCase):
    def test_order(self):
        keys = list(live.roster())
        self.assertEqual(len(set(keys)), 512)
        for c, cell in enumerate(live.CELLS):
            order = [k for k in keys if k[:2] == cell]
            for i in range(16):
                self.assertTrue(
                    all(k[2] == 196000 + c * 1000 + i for k in order[8 * i : 8 * i + 8])
                )
            for pos in range(8):
                self.assertEqual(
                    Counter(x[-1] for x in order[pos::8]), Counter({a: 2 for a in live.ARMS})
                )

    def test_disjoint(self):
        for classes in (10, 100):
            y = np.arange(50000) % classes
            old = live.partition(y, classes)[:3]
            fresh, _ = live.split(y, classes)
            self.assertEqual(len(np.unique(np.concatenate([*old, *fresh]))), 18400)
            for ids, n in zip(fresh, (3200, 8000, 2000)):
                self.assertEqual(len(ids), n)
                self.assertTrue((np.bincount(y[ids]) == n // classes).all())

    def test_permutation(self):
        orders, slots = live.orders(1234, "pair")
        np.testing.assert_array_equal(np.sort(orders, axis=1), np.tile(np.arange(8000), (2, 1)))
        self.assertEqual(Counter(slots), {0: 8, 1: 8})
        np.testing.assert_array_equal(orders, live.orders(1234, "one")[0][:2])

    def test_exit(self):
        x = torch.tensor([[0.0, 1.0]] * live.N)
        y = torch.zeros(live.N, dtype=torch.long)
        for arm in live.BANKS:
            looks, cuts = live.rule(2400, arm)
            idx = torch.from_numpy(live.orders(321, arm)[0][0])
            r = live.evaluate(lambda t: t, (x, y), idx, looks, cuts)
            self.assertEqual((r["images"], r["count"]), (looks[0], 0))
            r = live.evaluate(lambda t: t, (x, y + 1), idx, looks, cuts)
            self.assertEqual(r["stages"], [*looks, live.N])
            self.assertEqual(audit.unpack(r["bits"], live.N).sum(), live.N)
        with self.assertRaises(ArithmeticError):
            live.evaluate(lambda t: t * float("nan"), (x, y), None, [], [])

    def test_receipts(self):
        rows = []
        for key in live.roster():
            task, model, seed, arm = key
            target = 2400 if task == "cifar10" else 640
            length = 1024 if arm == "one" else (256 if arm in live.BANKS else 8000)
            grid = live.schedule(task, model, arm)
            row = dict(
                task=task,
                model=model,
                seed=seed,
                arm=arm,
                target=target,
                stop=160,
                secondary=0,
                weights="0" * 64,
                final_bits="00" * 1000,
                final_correct=0,
                solved=False,
                validation_ns=len(grid),
                audit_ns=1,
                setup_ns=1,
                update_ns=1,
                wall_ns=100,
                images=length * len(grid),
                checks=[
                    dict(
                        step=t * 10,
                        ns=1,
                        images=length,
                        bits="00" * (length // 8),
                        stages=[0],
                        count=0,
                    )
                    for t in grid
                ],
            )
            rows.append(row)
        self.assertTrue(audit.audit(rows)["passed"])
        rows[1]["weights"] = "1" * 64
        self.assertFalse(audit.audit(rows)["passed"])
        rows[3]["checks"][0]["count"] = 1
        with self.assertRaises(ValueError):
            audit.audit(rows)
