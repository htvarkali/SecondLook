"""Synthetic audit fixtures. No images, timings, or launcher imports."""

import json
import unittest

import numpy as np

from verify import audit

# A=tail, B=twin, C=screen, D=stride. Fixed PCG64 Williams squares from the protocol.
SQUARES = (
    [
        "CBAD",
        "DABC",
        "BDCA",
        "ACDB",
        "DABC",
        "CBAD",
        "BDCA",
        "ACDB",
        "DACB",
        "CDBA",
        "ABDC",
        "BCAD",
        "ABCD",
        "CADB",
        "BDAC",
        "DCBA",
    ],
    [
        "DCAB",
        "CBDA",
        "ADBC",
        "BACD",
        "ACBD",
        "DBCA",
        "BADC",
        "CDAB",
        "ACDB",
        "BDCA",
        "CBAD",
        "DABC",
        "BADC",
        "ACBD",
        "CDAB",
        "DBCA",
    ],
)
TASKS = ("noisy100", "tiny200")
POLICIES = {t: {"start": 210, "prefix": 512, "target": 120, "cutoff": 0} for t in TASKS}


def pack(bits):
    return np.packbits(bits, bitorder="big").tobytes().hex()


def totals(row):
    row["images"] = sum(c["images"] for c in row["checks"])
    row["validation_ns"] = sum(c["ns"] for c in row["checks"])


def fixture(missed=False):
    rows = []
    for i in range(16):
        for d in (i % 2, 1 - i % 2):
            seed = 281000 + d * 1000 + i
            order = np.random.Generator(np.random.PCG64(seed + 500000)).permutation(6000)
            final = np.zeros(6000, dtype=np.uint8)
            final[order[512:632] if missed and seed == 281000 else order[:120]] = 1
            for letter in SQUARES[d][i]:
                arm = ("tail", "twin", "screen", "stride")["ABCD".index(letter)]
                checks = []
                for step in [210, 230, 240] if arm == "stride" else [210, 220, 230, 240]:
                    bits = final if step == 240 else np.zeros(6000, dtype=np.uint8)
                    stages = [int(bits.sum())]
                    if arm == "screen":
                        bits = bits[order]
                        stage = int(bits[:512].sum())
                        if stage == 0:
                            bits, stages = bits[:512], [0]
                        else:
                            stages.insert(0, stage)
                    checks.append(
                        {
                            "step": step,
                            "images": len(bits),
                            "ns": 3,
                            "count": stages[-1],
                            "stages": stages,
                            "bits": pack(bits),
                        }
                    )
                row = {
                    "task": TASKS[d],
                    "seed": seed,
                    "arm": arm,
                    "stop": 240,
                    "solved": len(bits) == 6000,
                    "wall_ns": 100,
                    "setup_ns": 10,
                    "update_ns": 70,
                    "audit_ns": 10,
                    "secondary": 23,
                    "target": 120,
                    "final_correct": 120,
                    "final_bits": pack(final),
                    "weights": "af" * 32,
                    "checks": checks,
                }
                totals(row)
                rows.append(row)
    return rows


class AuditTest(unittest.TestCase):
    def test_clean(self):
        result = audit(fixture(), POLICIES)
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched_positions_checked"], 32 * (11 * 6000 + 6000 + 1536))
        self.assertFalse(result["terminal_misses"])
        json.dumps(result, allow_nan=False)

    def test_rejected_real_hit_is_separate(self):
        result = audit(fixture(missed=True), POLICIES)
        self.assertTrue(result["passed"])
        self.assertEqual(result["terminal_misses"], [["noisy100", 281000, "screen"]])

    def test_reject_malformed(self):
        for field, value in (
            ("setup_ns", True),
            ("weights", "xyz"),
            ("wall_ns", 80),
            ("audit_ns", 0),
            ("validation_ns", 11),
            ("images", 1),
            ("target", 200),
            ("stop", 230),
            ("solved", 1),
            ("extra", 0),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = fixture()
                rows[0][field] = value
                audit(rows, POLICIES)
        for field, value in (
            ("bits", "00"),
            ("ns", 0),
            ("step", 100),
            ("stages", [False]),
            ("count", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = fixture()
                rows[0]["checks"][0][field] = value
                audit(rows, POLICIES)

    def test_schedule_and_roster(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            audit(rows[:-1], POLICIES)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "roster"):
            audit(rows, POLICIES)
        rows = fixture()
        rows[3]["checks"][1]["step"] = 220
        with self.assertRaisesRegex(ValueError, "schedule"):
            audit(rows, POLICIES)

    def test_wrong_stage_and_full_hit_ignored(self):
        rows = fixture()
        rows[0]["checks"][0]["bits"] = "ff" * 64
        with self.assertRaisesRegex(ValueError, "screen exit"):
            audit(rows, POLICIES)
        rows = fixture()
        rows[1]["checks"][1] = {**rows[1]["checks"][-1], "step": 220}
        with self.assertRaisesRegex(ValueError, "Incorrect hit"):
            audit(rows, POLICIES)

    def test_equal_state_discrepancy(self):
        for key, value in (
            ("weights", "ab" * 32),
            ("secondary", 45),
            ("final_bits", "ff" * 15 + "00" * 735),
        ):
            with self.subTest(key=key):
                rows = fixture()
                rows[0][key] = value
                self.assertFalse(audit(rows, POLICIES)["passed"])

    def test_nonterminal_overlap_and_control_drift(self):
        rows = fixture()
        rows[1]["checks"][0].update(count=1, stages=[1], bits="80" + "00" * 749)
        result = audit(rows, POLICIES)
        self.assertFalse(result["passed"])
        self.assertIn("prediction mismatch", str(result["conflicts"]))
        row = rows[1]
        row["checks"] = [row["checks"][0], {**row["checks"][-1], "step": 220}]
        row["stop"] = 220
        totals(row)
        self.assertIn("tail/twin outcome mismatch", str(audit(rows, POLICIES)["conflicts"]))


if __name__ == "__main__":
    unittest.main()
