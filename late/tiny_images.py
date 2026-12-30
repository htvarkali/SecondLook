"""Load a fixed, class-balanced subset of Stanford Tiny ImageNet training images.

See DATA.md for download and attribution. No extraction or network access.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ARCHIVE = "tiny-imagenet-200.zip"
SIZE = 248_100_043
SHA256 = "6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821"
ROOT = "tiny-imagenet-200"
CLASSES, PER_CLASS, TAKE = 200, 500, 120


def _verify(stream):
    if stream.seek(0, 2) != SIZE:
        raise ValueError(f"Unexpected {ARCHIVE} size, expected {SIZE} bytes")
    stream.seek(0)
    digest = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for {ARCHIVE}")


def _selection(archive):
    ids = sorted(archive.read(f"{ROOT}/wnids.txt").decode("ascii").splitlines())
    if len(ids) != CLASSES or len(set(ids)) != CLASSES:
        raise ValueError("Unexpected Tiny ImageNet class list")
    training = [
        name
        for name in archive.namelist()
        if name.startswith(f"{ROOT}/train/") and name.endswith(".JPEG")
    ]
    if len(training) != CLASSES * PER_CLASS:
        raise ValueError("Unexpected number of training JPEGs")
    available = set(training)
    selected = []
    for wnid in ids:
        names = sorted(f"{ROOT}/train/{wnid}/images/{wnid}_{i}.JPEG" for i in range(PER_CLASS))
        if not available.issuperset(names):
            raise ValueError(f"Missing training image for {wnid}")
        selected.extend(names[:TAKE])
    return selected


def load(folder):
    """Return contiguous RGB uint8 images (24000, 3, 32, 32) and sorted int64 labels."""
    with (Path(folder) / ARCHIVE).open("rb") as stream:
        _verify(stream)
        with ZipFile(stream) as archive:
            names = _selection(archive)
            x = np.empty((len(names), 3, 32, 32), dtype=np.uint8)
            for i, name in enumerate(names):
                with Image.open(BytesIO(archive.read(name)), formats=["JPEG"]) as image:
                    if image.size != (64, 64) or image.mode not in ("RGB", "L"):
                        raise ValueError(f"Unexpected JPEG shape or mode in {name}")
                    rgb = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
                    x[i] = np.asarray(rgb).transpose(2, 0, 1)
    return x, np.repeat(np.arange(CLASSES, dtype=np.int64), TAKE)
