"""Offline, train-only access to the Toronto CIFAR binary releases.

Call fetch(folder) explicitly to obtain both archives, then load(name, folder).
The archive hashes cover the full releases. Only the training members are
opened as records. No paths are extracted to disk and no pickle is read.

Layout and attribution: https://www.cs.toronto.edu/~kriz/cifar.html
SHA-256 and sizes: TensorFlow Datasets, tensorflow_datasets/url_checksums/
cifar10.txt and cifar100.txt in https://github.com/tensorflow/datasets
"""

import hashlib
import os
import ssl
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

_BASE = "https://cave.cs.toronto.edu/kriz/"
# Filename, compressed byte count, SHA-256, number of classes, train members
# in canonical record order. Archive member order is immaterial.
_ARCHIVES = {
    "cifar10": (
        "cifar-10-binary.tar.gz",
        170052171,
        "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
        10,
        tuple(f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)),
    ),
    "cifar100": (
        "cifar-100-binary.tar.gz",
        168513733,
        "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec",
        100,
        ("cifar-100-binary/train.bin",),
    ),
}
_COUNT = 50_000


def _verify(source, size, digest):
    source.seek(0)
    if (
        os.fstat(source.fileno()).st_size != size
        or hashlib.file_digest(source, "sha256").hexdigest() != digest
    ):
        raise ValueError(f"Incorrect archive size or SHA-256 for {source.name}")
    source.seek(0)


def fetch(folder):
    """Download both binary archives. Reject damaged local copies without replacing them."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    for filename, size, digest, _, _ in _ARCHIVES.values():
        path = root / filename
        if path.exists():
            with path.open("rb") as source:
                _verify(source, size, digest)
            continue

        context = ssl.create_default_context()
        # Some python.org macOS installations lack a bundled CA file.
        if not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
            context.load_verify_locations("/etc/ssl/cert.pem")
        url = _BASE + filename
        with TemporaryDirectory(dir=root) as stage:
            temporary = Path(stage) / filename
            with (
                temporary.open("w+b") as target,
                urlopen(url, context=context, timeout=90) as response,
            ):
                if response.status != 200 or response.url != url:
                    raise ValueError(f"Unexpected response for {url}")
                while chunk := response.read(1 << 20):
                    if target.tell() + len(chunk) > size:
                        raise ValueError(f"Oversized archive for {filename}")
                    target.write(chunk)
                _verify(target, size, digest)
            temporary.replace(path)


def load(name, folder):
    """Return the train split as contiguous RGB uint8 NCHW images and int64 labels.

    Accepts 'cifar10' or 'cifar100'. The latter always uses the fine label.
    Reads a local verified archive, with no network or evaluation-split access.
    """
    if name not in _ARCHIVES:
        raise ValueError("Expected 'cifar10' or 'cifar100'")
    filename, size, digest, classes, names = _ARCHIVES[name]
    label_bytes = 1 if classes == 10 else 2
    width = label_bytes + 3 * 32 * 32
    rows = _COUNT // len(names)
    pending = {key: i * rows for i, key in enumerate(names)}

    with (Path(folder) / filename).open("rb") as source:
        _verify(source, size, digest)
        images = np.empty((_COUNT, 3, 32, 32), dtype=np.uint8)
        labels = np.empty(_COUNT, dtype=np.int64)
        with tarfile.open(fileobj=source, mode="r|gz", bufsize=1 << 16) as archive:
            for member in archive:
                if member.name not in pending:
                    continue
                if not member.isfile() or member.size != rows * width:
                    raise ValueError(f"Invalid training member {member.name}")
                base = pending.pop(member.name)
                # Read bounded batches from the regular-file stream in memory.
                with archive.extractfile(member) as stream:
                    for offset in range(0, rows, 1024):
                        count = min(1024, rows - offset)
                        data = stream.read(count * width)
                        batch = np.frombuffer(data, np.uint8).reshape(count, width)
                        dest = slice(base + offset, base + offset + count)
                        labels[dest] = batch[:, label_bytes - 1]
                        images[dest] = batch[:, label_bytes:].reshape(count, 3, 32, 32)
                if not pending:
                    break

    if pending:
        raise ValueError(f"Missing training members in {filename}: {sorted(pending)}")
    counts = np.bincount(labels, minlength=classes)
    if len(counts) != classes or not np.all(counts == _COUNT // classes):
        raise ValueError(f"Invalid training class frequencies for {name}")
    return images, labels
