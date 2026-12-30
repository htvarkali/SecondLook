"""Verified local UCI inputs for the two 26-class restart tasks."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch


ARCHIVES = {
    "letter": "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f",
    "isolet": "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053",
}
ORDER_SHA = {
    "letter": "8b766eab73c93707a987f646104073967e7e37250bcda4ac323d247dd82d5457",
    "isolet": "8b1038fe9bac5f257b9841e943874916a608831fd949b8882168c4b4f1fb0ae3",
}
# Development count, total count, feature dimension.
SIZES = {"letter": (16000, 20000, 16), "isolet": (6238, 7797, 617)}


def _speech_part(archive, member, n):
    # UCI uses Unix compress inside the ZIP. Only verified bytes reach gzip.
    decoded = subprocess.run(
        ["/usr/bin/gzip", "-dc"], input=archive.read(member), timeout=30,
        capture_output=True, check=True, env={"LC_ALL": "C"}
    ).stdout
    rows = np.loadtxt(BytesIO(decoded), delimiter=",")
    if rows.shape != (n, 618):
        raise ValueError("ISOLET member shape changed")
    return rows


def _raw(name, root):
    if name not in ARCHIVES:
        raise ValueError("Expected letter or isolet")
    path = Path(root) / f"{name}.zip"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 11_000_000:
        raise ValueError(f"Expected verified local {name}.zip")
    source = path.read_bytes()
    if sha256(source).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Unexpected {name} archive digest")
    with ZipFile(BytesIO(source)) as archive:
        if name == "letter":
            data = archive.read("letter-recognition.data")
            rows = np.loadtxt(BytesIO(data), delimiter=",", converters={0: lambda c: ord(c)-65})
            x, labels = rows[:, 1:], rows[:, 0]
        else:
            rows = np.vstack((_speech_part(archive, "isolet1+2+3+4.data.Z", 6238),
                              _speech_part(archive, "isolet5.data.Z", 1559)))
            x, labels = rows[:, :-1], rows[:, -1]-1
    _, total, features = SIZES[name]
    if (x.shape != (total, features) or not np.isfinite(x).all()
            or not np.array_equal(np.unique(labels), np.arange(26))):
        raise ValueError(f"Unexpected {name} shape, labels or features")
    return x, labels.astype(np.int64)


def _indices(name, y):
    development, total, _ = SIZES[name]
    train, progress = train_test_split(
        np.arange(development), test_size=520, stratify=y[:development], random_state=74531
    )
    parts = train, progress, np.arange(development, total)
    if sha256(np.concatenate(parts).astype("<i8").tobytes()).hexdigest() != ORDER_SHA[name]:
        raise ValueError(f"{name} partition drift")
    return parts


def panels(name, root):
    """Return train, progress and secondary CPU tensor pairs. Load once outside timers."""
    x, y = _raw(name, root)
    parts = _indices(name, y)
    transform = StandardScaler().fit(x[parts[0]])
    return tuple((torch.from_numpy(transform.transform(x[i]).astype(np.float32)),
                  torch.from_numpy(y[i])) for i in parts)
