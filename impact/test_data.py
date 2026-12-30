"""Archive safety and split checks. Set IMPACT_DATA for the two full input tests."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from impact import data


class DatasetTests(unittest.TestCase):
    def test_invalid_inputs_fail_before_decompression(self):
        with TemporaryDirectory() as tmp, patch("impact.data.subprocess.run") as external:
            with self.assertRaisesRegex(ValueError, "letter or isolet"):
                data.panels("../isolet", tmp)
            with self.assertRaisesRegex(ValueError, "local"):
                data.panels("isolet", tmp)
            (Path(tmp)/"isolet.zip").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "digest"):
                data.panels("isolet", tmp)
            external.assert_not_called()

    def test_train_only_scaling(self):
        x = np.array([[1., 2.], [3., 2.], [43., 62.], [-39., -78.]])
        y = np.array([1, 2, 3, 4])
        groups = ([0, 1], [2], [3])
        with patch.object(data, "_raw", return_value=(x, y)), \
                patch.object(data, "_indices", return_value=groups):
            train, progress, secondary = data.panels("letter", ".")
        torch.testing.assert_close(train[0], torch.tensor([[-1., 0.], [1., 0.]]))
        torch.testing.assert_close(progress[0], torch.tensor([[41., 60.]]))
        torch.testing.assert_close(secondary[0], torch.tensor([[-41., -80.]]))

    def test_partition_digest(self):
        with self.assertRaisesRegex(ValueError, "partition drift"):
            data._indices("letter", np.arange(20000) % 26)


@unittest.skipUnless(os.getenv("IMPACT_DATA"), "set IMPACT_DATA to the local archive folder")
class FullDatasetTests(unittest.TestCase):
    def check_panels(self, name, dim, sizes, overlaps):
        panels = data.panels(name, os.environ["IMPACT_DATA"])
        self.assertEqual(len(panels), 3)
        for (x, y), n in zip(panels, sizes):
            self.assertEqual(tuple(x.shape), (n, dim))
            self.assertEqual(tuple(y.shape), (n,))
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(y.dtype, torch.long)
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(torch.unique(y).tolist(), list(range(26)))
        train = panels[0][0]
        self.assertLess(train.mean(0).abs().max().item(), 1e-6)
        seen = {row.tobytes() for row in train.numpy()}
        for (x, _), expected in zip(panels[1:], overlaps):
            self.assertEqual(sum(row.tobytes() in seen for row in x.numpy()), expected)

    def test_letter(self):
        self.check_panels("letter", 16, [15480, 520, 4000], [47, 370])

    def test_isolet(self):
        self.check_panels("isolet", 617, [5718, 520, 1559], [0, 0])
