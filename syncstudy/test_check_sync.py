"""Tests using synthetic bit strings and clocks. No network, images or training."""

import json
import unittest

import numpy as np
from check_sync import _roster, _stages, audit

N = 6000


def pack(bits):
    return np.packbits(bits, bitorder="big").tobytes().hex()


def at_counts(size, *pairs):
    out = np.zeros(size, dtype=np.uint8)
    start = total = 0
    for end, count in pairs:
        out[start : start + count - total] = 1
        start, total = end, count
    return out


def fixture(miss=None):
    """All first hits verified except optional first or terminal misses on one start."""
    rows = []
    ones = "ff" * 750
    order = np.random.default_rng(391000 + 600000).permutation(N)
    rare = np.zeros(N, dtype=np.uint8)
    rare[order[-486:]] = 1
    for task, seed, arms in _roster():
        for arm in arms:
            start = 140 if task == "noisy100" else 100
            selected = seed == 391000 and miss is not None
            screen = arm in ("one", "pair")
            short = 3584 if arm == "one" else 2560
            checks = []
            final = ones
            final_correct = N
            solved = True
            if selected and miss == "terminal":
                for step in range(start, 240, 20 if arm == "stride" else 10):
                    n = short if screen else N
                    checks.append(
                        dict(step=step, images=n, count=0, stages=[0], bits="00" * (n // 8))
                    )
                start = 240
            if selected:
                if screen:
                    checks.append(
                        dict(
                            step=start, images=short, count=0, stages=[0], bits="00" * (short // 8)
                        )
                    )
                    if miss == "terminal":
                        solved = False
                    else:
                        start += 10
                else:
                    checks.append(
                        dict(step=start, images=N, count=486, stages=[486], bits=pack(rare))
                    )
                if not screen or miss == "terminal":
                    final = pack(rare)
                    final_correct = 486
            if final == ones:
                stages = [short, N] if screen else [N]
                checks.append(dict(step=start, images=N, count=N, stages=stages, bits=ones))
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    arm=arm,
                    wall_ns=100,
                    checks=checks,
                    images=sum(x["images"] for x in checks),
                    secondary=111,
                    solved=solved,
                    stop=start,
                    weights="af" * 32,
                    final_bits=final,
                    final_correct=final_correct,
                    audit_ns=10,
                )
            )
    return rows


class SyncAudit(unittest.TestCase):
    def test_complete(self):
        rows = fixture()
        self.assertEqual(
            [r["arm"] for r in rows[:6]], ["stride", "one", "fast", "legacy", "pair", "twin"]
        )
        self.assertEqual(
            [r["arm"] for r in rows[-6:]], ["twin", "legacy", "fast", "one", "stride", "pair"]
        )
        result = audit(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched_positions_checked"], 72 * 11 * N)
        self.assertFalse(result["terminal_misses"] or result["first_hit_misses"])
        json.dumps(result, allow_nan=False)

    def test_misses(self):
        for case in ("early", "terminal"):
            result = audit(fixture(case))
            self.assertTrue(result["passed"])
            stop = 140 if case == "early" else 240
            tags = [["noisy100", 391000, arm, stop] for arm in ("one", "pair")]
            self.assertEqual(result["first_hit_misses"], tags)
            self.assertEqual(result["terminal_misses"], tags if stop == 240 else [])

    def test_exact_boundaries(self):
        for task, a, b, c, d in [("noisy100", 181, 201, 305, 265), ("tiny200", 37, 44, 64, 57)]:
            for first, second, size, stages in [
                (a, c, 2560, [a]),
                (a + 1, c, 4096, [a + 1, c]),
                (b, c + 1, N, [b, c + 1, 500]),
                (b + 1, c, N, [b + 1, 500]),
            ]:
                bits = at_counts(N, (2560, first), (4096, second), (N, 500))
                self.assertEqual(_stages(task, "pair", bits[:size]), (size, stages))
            self.assertEqual(_stages(task, "one", at_counts(3584, (3584, d))), (3584, [d]))
            bits = at_counts(N, (3584, d + 1), (N, 500))
            self.assertEqual(_stages(task, "one", bits), (N, [d + 1, 500]))

    def test_malformed(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit(rows[:-1])
        with self.assertRaisesRegex(ValueError, "roster"):
            audit([rows[1], rows[0], *rows[2:]])
        for field, value in [
            ("images", False),
            ("wall_ns", 0),
            ("audit_ns", -1),
            ("solved", 1),
            ("weights", "xx" * 32),
            ("extra", 2),
            ("secondary", 2001),
            ("final_correct", 1),
            ("stop", 240),
        ]:
            with self.subTest(key=field), self.assertRaises(ValueError):
                audit([{**rows[0], field: value}, *rows[1:]])
        for field, value in [
            ("bits", "00"),
            ("step", 160),
            ("images", 4096),
            ("stages", [True]),
            ("count", 5999),
            ("extra", 1),
        ]:
            with self.subTest(key=field), self.assertRaises(ValueError):
                bad = {**rows[0]["checks"][0], field: value}
                audit([{**rows[0], "checks": [bad]}, *rows[1:]])

    def test_bypass_and_missed_first_hit(self):
        rows = fixture()
        rows[4]["checks"][0]["stages"] = [2560, 4096, N]
        with self.assertRaisesRegex(ValueError, "cumulative"):
            audit(rows)
        rows = fixture("early")
        rows[1]["checks"][0].update(images=N, stages=[0, 0], bits="00" * 750)
        with self.assertRaisesRegex(ValueError, "screening exit"):
            audit(rows)
        rows = fixture("terminal")
        rows[0]["checks"][0] = {**rows[0]["checks"][-1], "step": 140}
        with self.assertRaisesRegex(ValueError, "Incorrect hit"):
            audit(rows)

    def test_corruption(self):
        for key, value in [("secondary", 222), ("weights", "cd" * 32)]:
            rows = fixture()
            rows[0][key] = value
            out = audit(rows)
            self.assertFalse(out["passed"])
            self.assertIn("terminal state mismatch", str(out["conflicts"]))
        rows = fixture("terminal")
        rows[4]["checks"][1].update(count=1, stages=[1], bits="80" + "00" * 319)
        self.assertIn("prediction mismatch", str(audit(rows)["conflicts"]))
        rows = fixture()
        rows[3]["checks"].insert(0, dict(step=140, images=N, count=0, stages=[0], bits="00" * 750))
        rows[3]["checks"][1]["step"] = 150
        rows[3].update(stop=150, images=12000)
        self.assertIn("control outcome mismatch", str(audit(rows)["conflicts"]))
