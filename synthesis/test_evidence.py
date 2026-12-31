"""Cross-check paper numbers against the archived study and replay summaries."""
import json
from pathlib import Path
import re
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def evidence(table):
    text = (HERE / "EVIDENCE.md").read_text()
    chunk = text.split(f"**Table {table}.**", 1)[1].split("\n\n")[1]
    return [[v.strip() for v in row.strip("|").split("|")] for row in chunk.splitlines()[2:]]


class EvidenceTests(unittest.TestCase):
    def test_estimates_and_intervals(self):
        contrasts = [
            ("late", ["average"]),
            ("syncstudy", ["pair vs average"]),
            ("readcost", ["joint vs full"]),
            ("replicate", ["joint vs full", "pair vs full"]),
            ("plaincheck", ["packed vs full", "fixed vs packed", "fresh vs packed", "history vs packed"]),
        ]
        expected = []
        for study, pairs in contrasts:
            cells = json.loads((ROOT / study / "results/analysis.json").read_text())["cells"]
            if isinstance(cells, dict):
                cells = [cells[task] for task in ("noisy100", "tiny200")]
            for label in pairs:
                for cell in cells:
                    c = cell["comparisons"][label]
                    ci = c["bootstrap"]
                    expected.append(f'{c["savings_pct"]:.2f} [{ci["lower_pct"]:.2f}, {ci["upper_pct"]:.2f}]')
        actual = [entry.replace("−", "-") for row in evidence(1) for entry in row[2:]]
        self.assertEqual(actual, expected)

    def test_training_attempts(self):
        totals = [0, 0]
        for name, n, failures, _ in evidence(3):
            study = re.search(r"\(\.\./([^/]+)/", name)[1]
            counts = [0, 0]
            with (ROOT / study / "results/attempts.jsonl").open() as f:
                for line in f:
                    record = json.loads(line)
                    counts[0] += 1
                    counts[1] += int(not record["solved"])
            self.assertEqual(counts, [int(n), int(failures)])
            totals = [a + b for a, b in zip(totals, counts)]
        self.assertEqual(totals, [1680, 165])

    def test_timed_loop_table(self):
        s = json.loads((HERE / "dial/results/summary.json").read_text())
        text = (HERE / "MANUSCRIPT.md").read_text()
        table = text.split("| Stream |", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
        arms = ("full", "single", "adaptive", "late_hindsight", "late_hindsight_adaptive")
        streams = ("plain-noisy100", "plain-tiny200", "residual-noisy100", "residual-tiny200")
        self.assertEqual(len(table), len(streams))
        for stream, row in zip(streams, table):
            data = s["replay"][stream]["arms"]
            self.assertEqual([v.strip() for v in row.strip("|").split("|")[1:]],
                             [f'{data[a]["total_s"]:.2f}' for a in arms])
