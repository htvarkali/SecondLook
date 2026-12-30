"""Synthetic, offline failure cases for the structural audit."""

import csv
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import audit
else:
    import audit


def fixture():
    return dict(testproblem="toy", optimizer="AdamOptimizer", random_seed=43,
                num_epochs=2, batch_size=4, train_log_interval=1, learning_rate=0.001,
                lr_sched_epochs=None, lr_sched_factors=None, weight_decay=None,
                hyperparams={"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
                train_losses=[1, 0.9, 0.8], train_accuracies=[0, 0.5, 1],
                minibatch_train_losses=[1.1, 1, 0.9, 0.8])


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(audit.SETTINGS, {"toy": audit.Setting(2, 4, 2, "1e-3", 0.00101)},
                              clear=True)
        settings.start()
        self.addCleanup(settings.stop)

    def test_missing_or_invalid(self):
        for changes in (dict(train_losses=[1, 0.8]), dict(train_accuracies=[0, None, 1]),
                        dict(train_accuracies=[0, 1.01, 1]), dict(train_losses=[0, False, 1]),
                        dict(train_losses=[1, float("nan"), 1]), dict(minibatch_train_losses=[]),
                        dict(minibatch_train_losses=[1, 1, 1, float("inf")]),
                        dict(train_log_interval=True), dict(learning_rate=0.00101),
                        dict(random_seed=44), dict(testproblem="other"), dict(hyperparams={})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit.training_curves(fixture() | changes, "toy", 43)
        partial = fixture()
        del partial["weight_decay"]
        with self.assertRaises(ValueError):
            audit.training_curves(partial, "toy", 43)

    def test_no_test_dependency_and_epoch_zero(self):
        expected = audit.training_curves(fixture(), "toy", 43)
        changed = fixture() | {"test_losses": None, "test_accuracies": [999]}
        self.assertEqual(expected, audit.training_curves(changed, "toy", 43))
        self.assertEqual(expected[0], (1, 0.9, 0.8))

    def test_duplicate_curves(self):
        rows = [audit.Entry("toy", s, "", 1, "") for s in (43, 44)]
        with patch.object(audit, "manifest", return_value=rows), patch.object(
                audit, "read_log", side_effect=[fixture(), fixture() | {"random_seed": 44}]):
            with self.assertRaisesRegex(ValueError, "duplicate epoch"):
                audit.audit(None)

    def test_offline_first_and_damage(self):
        entry = audit.Entry("toy", 43, "2019-02-15-17-19-05", 2, sha256(b"{}").hexdigest())
        with tempfile.TemporaryDirectory() as directory, patch.object(
                audit.subprocess, "check_output", return_value=b"{}") as download:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                audit.read_log(entry, root, False)
            download.assert_not_called()
            self.assertEqual(audit.read_log(entry, root, True), {})
            self.assertEqual(audit.read_log(entry, root, False), {})
            (root / (entry.digest + ".json")).write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                audit.read_log(entry, root, True)
            download.assert_called_once()


class InventoryTest(unittest.TestCase):
    def test_incomplete_or_unpinned_index(self):
        for rev, truncated in ((audit.REV, True), ("master", False)):
            with self.assertRaisesRegex(ValueError, "revision"):
                audit.check_index({"sha": rev, "truncated": truncated}, [])
        with self.assertRaisesRegex(ValueError, "grid"):
            audit.check_index({"sha": audit.REV, "truncated": False, "tree": []},
                              audit.manifest())

    def test_seed_coverage(self):
        entries = audit.manifest()
        self.assertEqual(len(entries), 30)
        self.assertEqual(sum(e.seed != 42 for e in entries), 27)
        for entry in entries:
            self.assertTrue(entry.url().startswith(audit.ROOT + "/"))
        with tempfile.TemporaryDirectory() as directory:
            damaged = Path(directory) / "bad.csv"
            with (audit.HERE / "archive.csv").open() as f:
                rows = list(csv.reader(f))
            for changed in (rows[:-1], rows[:-1] + [rows[1]]):
                with damaged.open("w", newline="") as f:
                    csv.writer(f).writerows(changed)
                with self.assertRaisesRegex(ValueError, "task/seed"):
                    audit.manifest(damaged)


if __name__ == "__main__":
    unittest.main()
