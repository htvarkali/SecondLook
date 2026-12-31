"""Pinned USPS and gas panels. Development never parses evaluation rows."""
import bz2
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


LIBSVM = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/"
URL = {
    "usps.bz2": LIBSVM + "usps.bz2",
    "usps.t.bz2": LIBSVM + "usps.t.bz2",
    "gas.zip": "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip",
}
SOURCE = {
    "usps.bz2": "3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f",
    "usps.t.bz2": "a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e",
    "gas.zip": "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4",
}
USPS_ROWS = 7291
USPS_PANEL = 2007
GAS_ROWS = (445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600)


def _verify(path):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def archive(folder, filename):
    """Verify cached files and install only a complete, verified download."""
    path = Path(folder) / filename
    if path.exists():
        _verify(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / filename
        with urlopen(URL[filename], timeout=90) as src, temp.open("wb") as dest:
            copyfileobj(src, dest)
        _verify(temp)
        temp.replace(path)
    return path


def _read(stream, rows, width, classes):
    """Both releases explicitly store all feature indices in ascending order."""
    values = np.loadtxt((line.replace(b":", b" ") for line in stream),
                        dtype=np.float64, ndmin=2, comments=None)
    if values.shape != (rows, 2 * width + 1) or not np.isfinite(values).all():
        raise ValueError("Unexpected data shape or nonfinite entry")
    if not np.all(values[:, 1::2] == np.arange(1, width + 1)):
        raise ValueError("Missing or unordered feature indices")
    labels = values[:, 0]
    if not np.isin(labels, np.arange(1, classes + 1)).all():
        raise ValueError("Invalid class label")
    return values[:, 2::2].copy(), labels.astype(np.int32) - 1


def _usps(folder, phase):
    with bz2.open(archive(folder, "usps.bz2")) as f:
        x, y = _read(f, USPS_ROWS, 256, 10)
    rng = np.random.Generator(np.random.PCG64(91000))
    dev = np.zeros(USPS_ROWS, dtype=bool)
    dev[rng.permutation(USPS_ROWS)[:USPS_PANEL]] = True
    if phase == "dev":
        panel, labels = x[dev], y[dev]
    else:
        with bz2.open(archive(folder, "usps.t.bz2")) as f:
            panel, labels = _read(f, USPS_PANEL, 256, 10)
    return x[~dev], y[~dev], panel, labels


def _gas_batches(z, numbers):
    batches = []
    for i in numbers:
        with z.open(f"Dataset/batch{i}.dat") as f:
            batches.append(_read(f, GAS_ROWS[i-1], 128, 6))
    x, y = zip(*batches)
    return np.concatenate(x), np.concatenate(y)


def _gas(folder, phase):
    with ZipFile(archive(folder, "gas.zip")) as z:
        x, y = _gas_batches(z, range(1, 8))
        panel, labels = _gas_batches(z, (8, 9) if phase == "dev" else (10,))
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1
    return (x - mean) / (2 * std), y, (panel - mean) / (2 * std), labels


def _features(x):
    rows, dim = x.shape
    out = np.zeros((rows, (dim // 8 + 1) * 8), dtype=np.float32)
    out[:, :dim] = np.rint(np.clip(x, -1, 1) * 7)
    out[:, dim] = 4
    return out


def load(path, name, phase):
    """Return training features, training labels, panel features and panel labels."""
    if name not in ("usps", "gas") or phase not in ("dev", "test"):
        raise ValueError("Expected usps or gas, and dev or test")
    loader = _usps if name == "usps" else _gas
    x, y, panel, labels = loader(path, phase)
    order = np.random.Generator(np.random.PCG64(91001)).permutation(len(labels))
    return _features(x), y, _features(panel[order]), labels[order]
