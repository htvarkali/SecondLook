"""Split and input integrity checks. Tests never download data."""
import gzip
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import datasets_local as ds

# Hash C-order, little-endian float32 images followed by int64 labels, in loader order.
FINGERPRINTS = {
    "digits": (
        "86fb1c0c7f8d56c5c74b2ef397bd7d73af4925e9f55cd1b0318849dc7defb5aa",
        "7b3d27ceca7b0800f14961789579cddbc371de72a366d6896782f1403f6868a0",
    ),
    "fashion": (
        "0795200e7ef1ff0a53480f0a2b003a9bc2180546ca714ee20e8b94f475cc77b0",
        "5ece457a4601cef3517450af5c60b26e3c88ce35c3bade19b6ba4e7954b82b09",
    ),
}


class TestDatasets(unittest.TestCase):
    def check_split(self, name, side, counts):
        train, ytrain, val, yval = ds.load_data(name)
        for i, (images, labels) in enumerate(((train, ytrain), (val, yval))):
            n = sum(counts[i])
            self.assertEqual(images.shape, (n, 1, side, side))
            self.assertEqual(labels.shape, (n,))
            self.assertEqual(images.dtype, np.float32)
            self.assertEqual(labels.dtype, np.int64)
            self.assertTrue(images.flags.c_contiguous)
            self.assertTrue(np.all((0 <= images) & (images <= 1)))
            np.testing.assert_array_equal(np.bincount(labels), counts[i])
            digest = hashlib.sha256(images.astype("<f4", copy=False))
            digest.update(labels.astype("<i8", copy=False))
            self.assertEqual(digest.hexdigest(), FINGERPRINTS[name][i])
        # Distinct source rows alone would not exclude identical pixel arrays.
        seen = {image.tobytes() for image in train}
        self.assertTrue(all(image.tobytes() not in seen for image in val))

    def test_digits(self):
        self.check_split("digits", 8, ([142, 146, 142, 146, 145, 145, 145, 143, 139, 144],
                                       [36, 36, 35, 37, 36, 37, 36, 36, 35, 36]))

    def test_fashion(self):
        if not any((ds.DATA / name).exists() for name in ds.SHA256):
            self.skipTest("Run python extensions/datasets_local.py fetch for Fashion-MNIST")
        self.check_split("fashion", 28, ([1000] * 10, [200] * 10))
        with patch.object(ds.subprocess, "run") as download:
            ds.fetch()
            download.assert_not_called()

    def test_missing_corrupt_or_unknown_input_never_fetches(self):
        with TemporaryDirectory() as folder, patch.object(ds.subprocess, "run") as download:
            with self.assertRaises(ValueError):
                ds.load_data("unknown", folder)
            with self.assertRaises(FileNotFoundError):
                ds.load_data("fashion", folder)
            (Path(folder) / ds.IMAGES).write_bytes(b"not the expected file")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ds.load_data("fashion", folder)
            download.assert_not_called()

    def test_reject_invalid_idx(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ds.LABELS
            for magic, payload in [(2051, b"ab"), (2049, b"a")]:
                blob = gzip.compress(struct.pack(">II", magic, 2) + payload)
                path.write_bytes(blob)
                with patch.dict(ds.SHA256, {ds.LABELS: hashlib.sha256(blob).hexdigest()}):
                    with self.assertRaisesRegex(ValueError, "Invalid IDX"):
                        ds._read_idx(path.parent, ds.LABELS, (2,))

    def test_failed_fetch_does_not_install_unverified_bytes(self):
        with TemporaryDirectory() as folder, patch.object(ds, "DATA", Path(folder)):
            with patch.object(ds.subprocess, "run"), self.assertRaisesRegex(ValueError, "SHA-256"):
                ds.fetch()
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
