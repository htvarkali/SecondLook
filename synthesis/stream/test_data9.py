"""Synthetic panels and archive checks, with network access disabled."""
import bz2
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import data9 as d


def _rows(values, width):
    tail = " ".join(f"{i}:0" for i in range(2, width + 1))
    return "".join(f"{i+1} 1:{value} {tail}\n" for i, value in enumerate(values)).encode()


class Panels(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.enterContext(patch.dict(d.SOURCE))
        self.enterContext(patch.object(d, "urlopen", side_effect=AssertionError("network access")))

    def store(self, name, data):
        (self.folder / name).write_bytes(data)
        d.SOURCE[name] = sha256(data).hexdigest()

    def check_panel(self, x, y, width, values, labels):
        self.assertTrue(x.flags.c_contiguous and y.flags.c_contiguous)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(y.dtype, np.int32)
        self.assertEqual(x.shape, (len(values), width + 8))
        expected = np.zeros_like(x)
        expected[:, 0] = values
        expected[:, width] = 4
        np.testing.assert_array_equal(x, expected)
        np.testing.assert_array_equal(y, labels)

    @patch.object(d, "USPS_ROWS", 9)
    @patch.object(d, "USPS_PANEL", 6)
    def test_usps_dev_without_test_file(self):
        self.store("usps.bz2", bz2.compress(_rows((np.arange(9)-4)/7, 256)))
        x, y, v, lab = d.load(self.folder, "usps", "dev")
        self.check_panel(x, y, 256, [-4, -3, 0], [0, 1, 4])
        self.check_panel(v, lab, 256, [-2, 4, 1, 3, -1, 2], [2, 8, 5, 7, 3, 6])
        self.store("usps.t.bz2", bz2.compress(_rows([-2, -.5, .5, 2, 0, 1], 256)))
        x2, y2, v, lab = d.load(self.folder, "usps", "test")
        np.testing.assert_array_equal(x2, x)
        np.testing.assert_array_equal(y2, y)
        self.check_panel(v, lab, 256, [-7, 7, 4, 0, -4, 7], [0, 5, 2, 4, 1, 3])

    def gas_archive(self, phase):
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            for i in range(1, 8):
                z.writestr(f"Dataset/batch{i}.dat", _rows([0, 2], 128))
            if phase == "dev":
                z.writestr("Dataset/batch8.dat", _rows([0, 1, 2], 128))
                z.writestr("Dataset/batch9.dat", _rows([3, 4, 5], 128))
            else:
                z.writestr("Dataset/batch10.dat", _rows([-1, 1, 2, 3, 1, 0], 128))
        self.store("gas.zip", buf.getvalue())

    @patch.object(d, "GAS_ROWS", (2,)*7 + (3, 3, 6))
    def test_gas_training_statistics_and_disjoint_members(self):
        # Column 1 has training mean and population standard deviation both one.
        self.gas_archive("dev")
        x, y, v, lab = d.load(self.folder, "gas", "dev")
        self.check_panel(x, y, 128, [-4, 4]*7, [0, 1]*7)
        self.check_panel(v, lab, 128, [-4, 7, 4, 7, 0, 7], [0, 2, 2, 1, 1, 0])
        self.gas_archive("test")
        x2, y2, v, lab = d.load(self.folder, "gas", "test")
        np.testing.assert_array_equal(x2, x)
        np.testing.assert_array_equal(y2, y)
        self.check_panel(v, lab, 128, [-7, -4, 4, 0, 0, 7], [0, 5, 2, 4, 1, 3])

    def test_integrity_and_invalid_requests(self):
        path = self.folder / "usps.bz2"
        path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            d.load(self.folder, "usps", "dev")
        self.assertEqual(path.read_bytes(), b"damaged")
        with patch.object(d, "urlopen", return_value=BytesIO(b"truncated")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                d.load(self.folder, "gas", "dev")
        self.assertFalse((self.folder / "gas.zip").exists())
        for name, phase in (("unknown", "test"), ("gas", "invalid")):
            with self.assertRaises(ValueError):
                d.load(self.folder, name, phase)

    def test_invalid_input_rows(self):
        for raw in (b"1 1:0 1:0", b"0 1:0 2:1", b"1 1:inf 2:0", b"1 1:2"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                d._read(BytesIO(raw), 1, 2, 2)


if __name__ == "__main__":
    unittest.main()
