"""Synthetic probes only. No published evaluation rows, training or network calls."""
import contextlib
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import frontiers
from frontiers.probes import execute, parse, render

EXAMPLE = "Probe 1 | law | 20,20,1,19 55,55,1,2 85,80,0,1"


def _records(first, outcomes):
    records = []
    for j, hit in enumerate(outcomes):
        stop = 80 if hit is None else hit
        history = [.15]*(stop//5+1)
        if hit is not None:
            history[-1] = .8
        live = stop > 10
        records.append(dict(cell="synthetic", target=.8, method="Record", seed=first+j,
                            hit=hit, stop=stop, accuracy=history,
                            cheap=[float(j % 7)]*24 if live else [],
                            extra=[float(j % 3)]*4 if live else [],
                            control=[float(j % 4)]*4 if live else []))
    return records


class ProbeTests(unittest.TestCase):
    def test_canonical(self):
        example = parse("## Run\n\n"+EXAMPLE+"\nOther text")
        scaled = parse("Probe 77 | law | 85,80,0,4 20,20,1,76 55,55,1,8")
        self.assertEqual(example["key"], scaled["key"])
        self.assertEqual(example["number"], 1)
        self.assertEqual(parse("Probe 8 | budget | 05")["key"], "budget | 5")
        self.assertEqual(parse("Probe 9 | trees | 256")["kind"], "trees")

    def test_bad_inputs(self):
        for bad in ("", EXAMPLE+"\n"+EXAMPLE, "Probe -2 | budget | 50",
                    "Probe 1 | trees | 128", "Probe 1 | trees | 95", "Probe 1 | budget | 96",
                    "Probe 1 | budget | 4", "Probe 1 | law | 85,80,0,1 55,55,1,0",
                    "Probe 1 | law | 85,80,0,1 85,10,0,1", "Probe 1 | law | 20,20,1,1",
                    "Probe 1 | law | 20,20,1,1 20,20,1,2", "Probe 1 | law | 20,20,1,1 85,85,1,1",
                    "Probe 1 | law | 20,20,1,1 85,80,0,1001", "Probe 1 | budget | 75 extra"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_smoke_and_read_only_replay(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
            root = Path(tmp)
            (root/"NEXT.md").write_text(EXAMPLE)
            execute("run", root)
            results = root/"results/probe-1"
            self.assertEqual({p.name for p in results.iterdir()}, {"probe.csv", "NOTE.md"})
            file = results/"probe.csv"
            rows = list(csv.DictReader(file.read_text().splitlines()))
            self.assertEqual([r["oracle_ratio"] for r in rows], ["1743/1805"]*2)
            self.assertEqual([int(r["rejected"]) for r in rows], [187, 16])
            execute("replay", root)
            self.assertEqual(output.getvalue(), "Verified probe run\nVerified probe replay\n")
            file.write_bytes(b"altered")
            for stage in ("run", "replay"):
                with self.assertRaises(ValueError):
                    execute(stage, root)
            self.assertEqual(file.read_bytes(), b"altered")

    def test_known_boundary(self):
        results = render(parse("Probe 5 | law | 20,20,1,54 85,80,0,7"))
        for row in csv.DictReader(results["probe.csv"].decode().splitlines()):
            self.assertEqual((row["statistic"], row["oracle_ratio"]), ("size", "17/20"))

    def test_wine_interface_with_synthetic_records(self):
        train = _records(0, [30, 50, None, 70]*12)
        tune = _records(100, [30, 50, None, 70]*4)
        test = _records(200, [10, 15, 50, 70, None]*2)
        data = {("synthetic","fit"): train, ("synthetic","tune"): tune, ("synthetic","test"): test}
        study = SimpleNamespace(OUT=Path("."), FIT=("fit", "tune"), TEST=("test",),
                                CELLS=("synthetic",), load=lambda path, counts: data)
        with patch.object(frontiers, "study", study, create=True):
            for kind in ("trees | 16", "budget | 25"):
                results = render(parse("Probe 2 | "+kind))
                rows = list(csv.DictReader(results["probe.csv"].decode().splitlines()))
                self.assertEqual(len(rows), 10)
                self.assertEqual({r["cell"] for r in rows}, {"synthetic"})
                if kind.startswith("budget"):
                    self.assertTrue(all(r["cost"] == r["original_cost"] for r in rows
                                        if r["method"] in ("Paid", "Cheap", "WaitAll")))


if __name__ == "__main__":
    unittest.main()
