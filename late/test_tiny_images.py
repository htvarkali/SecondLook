"""Offline tests with synthetic JPEGs and a small in-memory archive."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

import tiny_images as data


def fixture(bad_name=False, bad_size=False):
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr(f"{data.ROOT}/wnids.txt", "n2\nn1\n")
        for wnid in ("n2", "n1"):
            for i in reversed(range(12)):
                size = (32, 32) if bad_size and i == 0 else (64, 64)
                color = i * 10 if wnid == "n1" else (i * 10, 18, 212)
                image = Image.new("L" if wnid == "n1" else "RGB", size, color)
                jpeg = BytesIO()
                image.save(jpeg, format="JPEG", quality=100)
                suffix = 80 if bad_name and i == 11 else i
                archive.writestr(
                    f"{data.ROOT}/train/{wnid}/images/{wnid}_{suffix}.JPEG", jpeg.getvalue()
                )
        archive.writestr(f"{data.ROOT}/test/images/never.JPEG", b"invalid")
        archive.writestr(f"{data.ROOT}/val/images/never.JPEG", b"invalid")
    return stream.getvalue()


def small_load(raw):
    with (
        patch.multiple(
            data, CLASSES=2, PER_CLASS=12, TAKE=3, SHA256=sha256(raw).hexdigest(), SIZE=len(raw)
        ),
        patch.object(Path, "open", return_value=BytesIO(raw)),
    ):
        return data.load(".")


class TinyImagesTest(unittest.TestCase):
    def test_order_rgb_and_layout(self):
        x, y = small_load(fixture())
        self.assertEqual(x.shape, (6, 3, 32, 32))
        self.assertTrue(x.flags.c_contiguous)
        self.assertEqual(x.dtype, np.uint8)
        self.assertEqual(y.dtype, np.int64)
        np.testing.assert_array_equal(y, [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(x[:3, 0, 0, 0], [0, 10, 100])
        np.testing.assert_array_equal(x[:3, 0], x[:3, 1])
        np.testing.assert_array_equal(x[:3, 0], x[:3, 2])
        np.testing.assert_allclose(x[-1, :, 0, 0], [100, 18, 212], atol=2)

    def test_archive_integrity(self):
        with self.assertRaisesRegex(ValueError, "size"):
            data._verify(BytesIO(b""))
        with patch.object(data, "SIZE", 4), self.assertRaisesRegex(ValueError, "SHA-256"):
            data._verify(BytesIO(b"oops"))

    def test_reject_missing_even_if_unselected(self):
        with self.assertRaisesRegex(ValueError, "Missing training"):
            small_load(fixture(bad_name=True))

    def test_reject_wrong_resolution(self):
        with self.assertRaisesRegex(ValueError, "shape or mode"):
            small_load(fixture(bad_size=True))


if __name__ == "__main__":
    unittest.main()
