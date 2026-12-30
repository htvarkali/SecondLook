"""Synthetic timing audits. These tests never launch model training."""
import csv
from io import StringIO
import unittest

from impact.analysis import ARMS, TASKS, render


def fixture():
    setup = {name: dict(development_ns=50_000_000, fit_ns=10_000_000,
                        compile_ns=1_000_000, filter_ns=2_500_001) for name in TASKS}
    rows = []
    for task in TASKS:
        for seed in range(64):
            success = seed % 2 == 0
            for i, arm in enumerate(ARMS):
                cert = arm == "Certified"
                buy = arm in ("Control", "Selective")
                rows.append(dict(task=task, seed=seed, arm=arm, order=(i+seed) % 8, limit=80,
                                 stop=35 if success else 80, solved=success, secondary=.75 if success else None,
                                 routed=buy or cert, bought=buy, forced=int(cert),
                                 observe_ns=0, screen_ns=0, check_ns=500 if cert else 0,
                                 probe_ns=500_000 if buy else 0, paid_ns=250_000 if buy else 0,
                                 elapsed_ns=(1 if cert else 2)*(1 if success else 3)*1_000_000))
    return rows, setup


def table(files, key):
    return list(csv.DictReader(StringIO(files[key+".csv"])))


class TimingAnalysisTests(unittest.TestCase):
    def test_ratios_pairing_and_overhead(self):
        rows, setup = fixture()
        files = render(rows, setup)
        self.assertEqual(files, render(list(reversed(rows)), setup))
        stats = table(files, "summary")
        self.assertEqual(len(stats), 16)
        for r in stats:
            self.assertEqual(float(r["ms_per_solve"]), 4 if r["arm"]=="Certified" else 8)
            self.assertEqual(float(r["secondary_mean"]), .75)
            self.assertEqual(int(r["forced_keep"]), 64 if r["arm"]=="Certified" else 0)
        contrasts = table(files, "contrasts")
        self.assertEqual(len(contrasts), 14)
        for r in contrasts:
            self.assertEqual(int(r["undefined"]), 0)
            for key in ("reduction_pct", "p025", "p975"):
                self.assertEqual(float(r[key]), 50)
        self.assertIn("6.500 ms per solve", files["REPORT.md"])
        self.assertIn("break even after 2 starts", files["REPORT.md"])

    def test_no_solve_and_no_saving(self):
        rows, setup = fixture()
        for r in rows:
            if r["arm"] == "Certified":
                r["elapsed_ns"] *= 3
            if r["arm"] == "Wait":
                r.update(solved=False, secondary=None)
        files = render(rows, setup)
        self.assertIn("no mean saving", files["REPORT.md"])
        for r in table(files, "contrasts"):
            if r["reference"] == "Wait":
                self.assertEqual(int(r["undefined"]), 4000)
                self.assertEqual(r["reduction_pct"], "")
                self.assertEqual((r["p025"], r["p975"]), ("", ""))
            else:
                self.assertEqual(float(r["reduction_pct"]), -50)

    def test_rare_solve_suppresses_interval_but_keeps_point(self):
        rows, setup = fixture()
        for r in rows:
            if r["arm"] == "Continue" and r["seed"] > 0:
                r.update(solved=False, secondary=None)
        for r in table(render(rows, setup), "contrasts"):
            if r["reference"] == "Continue":
                self.assertTrue(0 < int(r["undefined"]) < 4000)
                self.assertNotEqual(r["reduction_pct"], "")
                self.assertEqual((r["p025"], r["p975"]), ("", ""))

    def test_missing_duplicate_and_changed_decisions(self):
        rows, setup = fixture()
        for bad in (rows[:-1], rows+[rows[0]], rows[:-1]+[dict(rows[-1], limit=10)],
                    rows[:-1]+[dict(rows[-1], check_ns=99_000_000)]):
            with self.assertRaises(ValueError):
                render(bad, setup)
