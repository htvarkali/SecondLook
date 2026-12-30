"""Synthetic receipts for all four arms. No network or dataset dependencies."""

import json
import unittest

import numpy as np
from read_audit import N, _roster, _stages, audit


def table(target, first):
    # Reject an all-zero prefix. On a positive subtarget count, jump
    # to stage 4 and reject if the cumulative count is still just one.
    result = [[first]] + [[0] * target for _ in range(11)]
    result[first] = [-1] + [4] * (target - 1)
    result[4][:2] = [-1, -1]
    return result


def fixture(case=None):
    policies = {}
    tie = int(np.random.default_rng(481000 + 700000).integers(2**32))
    for task, t in (("noisy100", 486), ("tiny200", 117)):
        policies[task] = {
            arm: {"other_ticks": ticks, "safe": table(t, 1), "other": table(t, 3)}
            for arm, ticks in (("fixed", 0), ("adaptive", tie), ("joint", 2**32))
        }
    ones = "ff" * 750
    rare = np.zeros(N, dtype=np.uint8)
    rare[np.random.default_rng(481000 + 600000).permutation(N)[-486:]] = 1
    rare_word = np.packbits(rare, bitorder="big").tobytes().hex()
    rows = []
    for model, task, seed, arms in _roster():
        for arm in arms:
            screen = arm != "full"
            draw = int(np.random.default_rng(seed + 700000).integers(2**32))
            first = 1536 if arm == "joint" or (arm == "adaptive" and draw < tie) else 512
            n = first if screen else N
            step = 140 if task == "noisy100" else 100
            checks = []
            solved = True
            final, correct = ones, N
            if case and seed == 481000:
                if case == "terminal":
                    for j in range(step, 240, 10):
                        checks.append(
                            {
                                "step": j,
                                "images": n,
                                "count": 0,
                                "stages": [0],
                                "bits": "00" * (n // 8),
                            }
                        )
                    step = 240
                if screen:
                    checks.append(
                        {
                            "step": step,
                            "images": n,
                            "count": 0,
                            "stages": [0],
                            "bits": "00" * (n // 8),
                        }
                    )
                    if case == "terminal":
                        solved = False
                    else:
                        step += 10
                else:
                    checks.append(
                        {
                            "step": step,
                            "images": N,
                            "count": 486,
                            "stages": [486],
                            "bits": rare_word,
                        }
                    )
                if not screen or case == "terminal":
                    final, correct = rare_word, 486
            if final == ones:
                stages = [n, N] if screen else [N]
                checks.append(
                    {"step": step, "images": N, "count": N, "stages": stages, "bits": ones}
                )
            rows.append(
                {
                    "model": model,
                    "task": task,
                    "seed": seed,
                    "arm": arm,
                    "wall_ns": 10,
                    "audit_ns": 5,
                    "checks": checks,
                    "stop": step,
                    "solved": solved,
                    "final_correct": correct,
                    "final_bits": final,
                    "secondary": 210,
                    "weights": "23" * 32,
                    "images": sum(c["images"] for c in checks),
                }
            )
    return rows, policies


class ReadAuditTest(unittest.TestCase):
    def test_clean(self):
        rows, policies = fixture()
        self.assertEqual([r["arm"] for r in rows[:4]], ["adaptive", "fixed", "joint", "full"])
        self.assertEqual([r["arm"] for r in rows[-4:]], ["full", "joint", "adaptive", "fixed"])
        self.assertEqual(rows[192]["model"], "residual")
        self.assertEqual(rows[0]["checks"][0]["stages"], [512, N])  # Equal tick selects safe.
        report = audit(rows, policies)
        self.assertTrue(report["passed"])
        self.assertEqual(report["matched_positions_checked"], 64 * 7 * N)
        self.assertFalse(report["terminal_misses"] or report["first_hit_misses"])
        json.dumps(report, allow_nan=False)

    def test_missed_first_hit_and_terminal_miss(self):
        for case, step in (("early", 140), ("terminal", 240)):
            report = audit(*fixture(case))
            tags = [["noisy100", 481000, arm, step] for arm in ("fixed", "adaptive", "joint")]
            self.assertTrue(report["passed"])
            self.assertEqual(report["first_hit_misses"], tags)
            self.assertCountEqual(report["terminal_misses"], tags if step == 240 else [])

    def test_history_and_forced_completion(self):
        rule = table(117, 1)
        bits = np.zeros(N, dtype=np.uint8)
        bits[12] = 1
        self.assertEqual(_stages(rule, 117, bits[:2048]), [1, 1])
        with self.assertRaisesRegex(ValueError, "beyond"):
            _stages(rule, 117, bits)
        with self.assertRaisesRegex(ValueError, "Missing requested"):
            _stages(rule, 117, bits[:1024])
        bits[1024] = 1
        self.assertEqual(_stages(rule, 117, bits), [1, 2, 2])
        bits[:117] = 1
        self.assertEqual(_stages(rule, 117, bits), [117, 118])
        with self.assertRaisesRegex(ValueError, "full"):
            _stages(rule, 117, bits[:512])
        rule[0] = [0]
        self.assertEqual(_stages(rule, 117, bits), [118])

    def test_malformed_and_incomplete(self):
        rows, policies = fixture()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit(rows[:-1], policies)
        with self.assertRaisesRegex(ValueError, "roster"):
            audit([rows[1], rows[0], *rows[2:]], policies)
        for key, bad in [
            ("model", "residual"),
            ("seed", True),
            ("wall_ns", 0),
            ("audit_ns", -1),
            ("stop", 240),
            ("images", False),
            ("solved", 1),
            ("weights", "xz" * 32),
            ("final_correct", 0),
            ("secondary", 2001),
            ("rogue", True),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit([{**rows[0], key: bad}, *rows[1:]], policies)
        for key, bad in [
            ("images", 1536),
            ("step", 150),
            ("count", False),
            ("stages", [1536, N]),
            ("stages", [512, True]),
            ("bits", "00"),
            ("rogue", True),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                check = {**rows[0]["checks"][0], key: bad}
                audit([{**rows[0], "checks": [check]}, *rows[1:]], policies)
        policies["noisy100"]["fixed"]["other"][8][4] = 8
        with self.assertRaisesRegex(ValueError, "action"):
            audit(rows, policies)

    def test_integrity_and_stopping(self):
        for key, bad in [("secondary", 3), ("weights", "77" * 32)]:
            rows, policies = fixture()
            rows[0][key] = bad
            report = audit(rows, policies)
            self.assertFalse(report["passed"])
            self.assertIn("terminal state mismatch", str(report["conflicts"]))
        rows, policies = fixture("terminal")
        # Move the same 486 correct bits inside the screened prefix in the full record.
        bits = np.zeros(N, dtype=np.uint8)
        bits[np.random.default_rng(481000 + 600000).permutation(N)[:486]] = 1
        rows[3]["checks"][-1]["bits"] = np.packbits(bits).tobytes().hex()
        self.assertIn("prediction mismatch", str(audit(rows, policies)["conflicts"]))
        rows, policies = fixture()
        rows[0]["checks"].append({**rows[0]["checks"][0], "step": 150})
        rows[0].update(stop=150, images=2 * N)
        with self.assertRaisesRegex(ValueError, "Incorrect hit"):
            audit(rows, policies)
