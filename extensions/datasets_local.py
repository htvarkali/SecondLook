"""Offline image splits for the extension. Only the explicit fetch command uses a network."""
import argparse
import gzip
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[1] / ".study" / "data"
SPLIT_SEED = 20261230
BASE_URL = ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
            "b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion")
IMAGES = "train-images-idx3-ubyte.gz"
LABELS = "train-labels-idx1-ubyte.gz"
SHA256 = {
    IMAGES: "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    LABELS: "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
}


def _verify(path, name):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name}: {actual}")


def fetch():
    """Install verified training files atomically. Leave valid cache entries alone."""
    DATA.mkdir(parents=True, exist_ok=True)
    for name in (IMAGES, LABELS):
        target = DATA / name
        if target.is_file():
            _verify(target, name)
        else:
            with NamedTemporaryFile(dir=DATA, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                subprocess.run(
                    ["curl", "--disable", "--proto", "=https", "--fail", "--silent",
                     "--show-error", "--retry", "3", "--max-time", "180",
                     "--output", str(temporary), f"{BASE_URL}/{name}"],
                    check=True,
                )
                _verify(temporary, name)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"{SHA256[name]}  {name}")


def _read_idx(root, name, shape):
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python extensions/datasets_local.py fetch "
            "to populate the default cache."
        )
    _verify(path, name)
    # IDX uses a big-endian magic number followed by the axis lengths.
    header = struct.Struct(f">{len(shape) + 1}I")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(header.size)
        if len(raw) != header.size or header.unpack(raw) != (0x0800 + len(shape), *shape):
            raise ValueError(f"Invalid IDX header in {name}")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    if data.size != np.prod(shape):
        raise ValueError(f"Invalid IDX payload length in {name}")
    return data.reshape(shape)


def _indices(name, labels):
    train, validation = (None, 0.2) if name == "digits" else (10_000, 2_000)
    return train_test_split(
        np.arange(len(labels)), train_size=train, test_size=validation,
        random_state=SPLIT_SEED, stratify=labels,
    )


def load_data(name, root=None, *, validation_limit=None):
    """Return xtrain, ytrain, xval, yval. An optional root points to local IDX files."""
    if name == "digits":
        digits = load_digits()
        images, labels, scale = digits.images, digits.target, 16
    elif name == "fashion":
        cache = DATA if root is None else Path(root)
        images = _read_idx(cache, IMAGES, (60_000, 28, 28))
        labels = _read_idx(cache, LABELS, (60_000,))
        scale = 255
    else:
        raise ValueError("Expected 'digits' or 'fashion'")

    def subset(indices):
        x = np.ascontiguousarray(images[indices, None], dtype=np.float32)
        x /= np.float32(scale)
        return x, labels[indices].astype(np.int64, copy=False)

    train, validation = _indices(name, labels)
    return (*subset(train), *subset(validation[:validation_limit]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch"], help="Download Fashion-MNIST training files")
    parser.parse_args()
    fetch()
