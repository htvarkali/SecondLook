"""Only synthetic forests and in-memory fixture rows are used here."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from . import directions
from .filter import build


def fixture(feature=24):
    x = np.zeros((4, 28))
    x[:, feature] = [0, 1, 0, 1]
    y = np.ones((4, 28))
    y[:, :14] = x[:, feature, None]
    model = RandomForestRegressor(n_estimators=1, bootstrap=False, n_jobs=1).fit(x, y)
    policy = SimpleNamespace(cutoff=80, price=100., base=SimpleNamespace(models={"TimeRich":model}))
    runtime = SimpleNamespace(check=build(policy), paid=lambda row, control: 80 if row[feature] else 10)
    refs, actions = [], {}
    for i in (0, 1):
        refs.append(dict(seed=i, cheap=x[i, :24].tolist(), extra=x[i, 24:].tolist()))
        for name in ("Paid", "Selective"):
            actions[i, name] = dict(gate=True, limit=80 if i else 10)
    return policy, runtime, refs, actions


class DirectionTests(unittest.TestCase):
    def test_order_matters_and_both_signs(self):
        for f in range(24, 28):
            rows = directions.compare("tiny", *fixture(f))
            good, bad = rows if f < 26 else reversed(rows)
            self.assertEqual((good["post_keep"], good["post_stop"]), (1, 1))
            self.assertEqual((good["skip_second"], good["ordered_calls"]), (2, 4))
            self.assertEqual((bad["skip_second"], bad["ordered_calls"]), (0, 8))
            self.assertEqual(good["paid_agreements"], 2)

    def test_no_gate_or_no_first_measurement(self):
        args = fixture(0)
        for row in directions.compare("tiny", *args):
            self.assertEqual((row["skip_both"], row["ordered_calls"]), (2, 0))
            self.assertIsNone(row["conditional_share"])
        for a in args[-1].values():
            a["gate"] = False
        for row in directions.compare("tiny", *args):
            self.assertEqual((row["gated"], row["skip_both"], row["ordered_calls"]), (0, 0, 0))
            self.assertIsNone(row["conditional_share"])

    def test_wrong_actions_fail(self):
        policy, runtime, refs, actions = fixture()
        with patch.object(directions, "partial", return_value=1):
            with self.assertRaises(ValueError):
                directions.compare("tiny", policy, runtime, refs, actions)
        runtime.paid = lambda row, control: 10
        with self.assertRaises(ValueError):
            directions.compare("tiny", policy, runtime, refs, actions)

    def test_read_only_replay(self):
        rows = directions.compare("tiny", *fixture())
        with TemporaryDirectory() as tmp, patch.object(directions, "calculate", return_value=rows):
            root = Path(tmp)
            design = root/"NEXT.md"
            line = "Probe 7 | directions | 2"
            for wrong in (" "+line, line+"\n"+line, line[:-1]+"3", "Probe 0 | directions | 2"):
                design.write_text(wrong)
                with self.assertRaises(ValueError):
                    directions.execute("run", root)
            design.write_text("# Plan\n"+line+"\n")
            directions.execute("run", root)
            directions.execute("replay", root)
            folder = root/"results"/"probe-7"
            self.assertEqual({p.name for p in folder.iterdir()}, {"NOTE.md", "probe.csv"})
            (folder/"probe.csv").write_text("changed")
            for stage in ("run", "replay"):
                with self.assertRaises(ValueError):
                    directions.execute(stage, root)
