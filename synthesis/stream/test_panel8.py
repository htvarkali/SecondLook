"""Offline fixtures only. Run with python -m unittest test_panel8."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import panel8 as p


def _pack(codes, width):
    bits = sum(code << (width * i) for i, code in enumerate(codes))
    return bits.to_bytes((len(codes) * width + 7) // 8, "little")


def _literal_z(raw):
    # Literal codes suffice for small synthetic files, including width changes.
    out = bytearray(b"\x1f\x9d\x90")
    for start in range(0, len(raw), 8):
        out.extend(_pack(raw[start:start + 8], (start + 256).bit_length()))
    return out


def _text(array, delimiter=" "):
    f = BytesIO()
    np.savetxt(f, array, fmt="%.8g", delimiter=delimiter)
    return f.getvalue()


TRAIN = np.array([1, 2, 2] * 6 + [1])
TEST = np.array([2, 1, 1, 2, 1])


def _fixture(name, include_test):
    archive, nested = BytesIO(), BytesIO()
    with ZipFile(archive, "w") as z:
        with ZipFile(nested, "w") as rows:
            for part, labels, offset in (("train", TRAIN, 0), ("test", TEST, 20)):
                if part == "test" and not include_test:
                    continue
                ids = np.arange(len(labels)) + offset
                x = np.tile([0, 0, -1.2, -0.5, 0.5, 2.0], (len(ids), 1))
                x[:, 0] = (ids // 10) / 7
                x[:, 1] = (ids % 10 - 5) / 7
                if name == "har":
                    prefix = f"UCI HAR Dataset/{part}/"
                    rows.writestr(prefix + f"X_{part}.txt", _text(x))
                    rows.writestr(prefix + f"y_{part}.txt", _text(labels))
                else:
                    member = "isolet1+2+3+4.data.Z" if part == "train" else "isolet5.data.Z"
                    z.writestr(member, _literal_z(_text(np.column_stack((x, labels)), ",")))
        if name == "har":
            z.writestr("UCI HAR Dataset.zip", nested.getvalue())
    return archive.getvalue()


class Panel(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def read_fixture(self, name, phase):
        raw = _fixture(name, include_test=phase == "test")
        (self.folder / f"{name}.zip").write_bytes(raw)
        with patch.dict(p.SOURCE, {name: sha256(raw).hexdigest()}), \
             patch.dict(p.LAYOUT, {name: (6, 2, len(TRAIN), len(TEST))}), \
             patch.object(p, "urlopen", side_effect=AssertionError("unexpected download")):
            return p.load(self.folder, name, phase)

    def check_rows(self, x, y, ids, expected_labels):
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(y.dtype, np.int32)
        self.assertTrue(x.flags.c_contiguous and y.flags.c_contiguous)
        self.assertEqual(x.shape, (len(ids), 8))
        np.testing.assert_array_equal(x[:, 0] * 10 + x[:, 1] + 5, ids)
        np.testing.assert_array_equal(x[:, 2:], np.tile([-7, -4, 4, 7, 4, 0], (len(ids), 1)))
        np.testing.assert_array_equal(y, expected_labels - 1)

    def test_splits_and_transforms(self):
        # Class counts 7 and 12 give 1 and 2 dev rows respectively.
        kept = np.delete(np.arange(len(TRAIN)), [0, 2, 11])
        for name in ("har", "isolet"):
            with self.subTest(name=name):
                x, y, dev, labels = self.read_fixture(name, "dev")
                self.check_rows(x, y, kept, TRAIN[kept])
                self.check_rows(dev, labels, [11, 0, 2], TRAIN[[11, 0, 2]])
                x2, y2, test, labels = self.read_fixture(name, "test")
                np.testing.assert_array_equal(x2, x)
                np.testing.assert_array_equal(y2, y)
                self.check_rows(test, labels, [24, 23, 21, 20, 22], TEST[[4, 3, 1, 0, 2]])

    def test_intercept_alignment(self):
        for dim, width in ((7, 8), (8, 16), (561, 568), (617, 624)):
            x = p._features(np.zeros((2, dim), dtype=np.float32))
            self.assertEqual(x.shape, (2, width))
            np.testing.assert_array_equal(x[:, dim], [4, 4])
            self.assertEqual(np.count_nonzero(x), 2)

    def test_z_dictionary_and_clear(self):
        first = _pack([65, 257, 66, 257, 256, 0, 0, 0], 9)
        last = _pack([67, 68, 257], 9)
        self.assertEqual(p._uncompress(b"\x1f\x9d\x90" + first + last), b"AAABAACDCD")
        with self.assertRaises(ValueError):
            p._uncompress(b"\x1f\x9d\x90" + _pack([300], 9))

    def test_archive_integrity(self):
        raw = b"synthetic archive bytes"
        with patch.dict(p.SOURCE, {"har": sha256(raw).hexdigest()}), \
             patch.object(p, "urlopen", side_effect=[BytesIO(b"bad"), BytesIO(raw)]) as opened:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                p.archive(self.folder, "har")
            self.assertFalse(list(self.folder.iterdir()))
            path = p.archive(self.folder, "har")
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(opened.call_args.args, (p.URL["har"],))
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                p.archive(self.folder, "har")
            self.assertEqual(path.read_bytes(), b"damaged")

    def test_reject_unknown_dataset_or_phase_before_loading(self):
        with patch.object(p, "archive", side_effect=AssertionError("unexpected file access")):
            for name, phase in (("other", "dev"), ("har", "validation")):
                with self.assertRaises(ValueError):
                    p.load(self.folder, name, phase)


if __name__ == "__main__":
    unittest.main()
