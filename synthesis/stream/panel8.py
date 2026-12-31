"""Pinned UCI archives and deterministic row splits for the network experiment."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


SOURCE = {
    "har": "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    "isolet": "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053",
}
URL = {
    "har": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "isolet": "https://archive.ics.uci.edu/static/public/54/isolet.zip",
}
# Columns before padding, classes, official training rows, official test rows.
LAYOUT = {"har": (561, 6, 7352, 2947), "isolet": (617, 26, 6238, 1559)}


def _verify(path, name):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE[name]:
        raise ValueError(f"SHA-256 mismatch for {name}.zip at {path}")


def archive(folder: Path, name: str) -> Path:
    """Download only on cache miss. Never unpack or install unverified bytes."""
    url = URL[name]
    path = folder / f"{name}.zip"
    if path.exists():
        _verify(path, name)
        return path
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as cache:
        temp = Path(cache) / path.name
        with urlopen(url, timeout=90) as response, temp.open("wb") as f:
            copyfileobj(response, f)
        _verify(temp, name)
        temp.replace(path)
    return path


def _uncompress(data):
    """Decode ISOLET's Unix compress format (16-bit block-mode LZW)."""
    if data[:3] != b"\x1f\x9d\x90":
        raise ValueError("Unexpected ISOLET .Z header")
    literals = [bytes([i]) for i in range(256)] + [b""]  # 256 clears the dictionary
    table = literals.copy()
    previous = b""
    result = bytearray()
    pos, width = 3, 9
    while pos < len(data):
        # Codes are packed in groups of eight. A clear discards the group's tail.
        group = data[pos:pos + width]
        pos += width
        bits = int.from_bytes(group, "little")
        mask = (1 << width) - 1
        for _ in range(len(group) * 8 // width):
            code = bits & mask
            bits >>= width
            if code == 256:
                table = literals.copy()
                previous = b""
                width = 9
                break
            if code < len(table):
                entry = table[code]
            elif code == len(table) and previous:
                entry = previous + previous[:1]
            else:
                raise ValueError("Invalid ISOLET .Z code")
            if previous and len(table) < 65536:
                table.append(previous + entry[:1])
            result.extend(entry)
            previous = entry
        if len(table) == 1 << width and width < 16:
            width += 1
    return result


def _read(z, name, part):
    if name == "har":
        with ZipFile(BytesIO(z.read("UCI HAR Dataset.zip"))) as nested:
            prefix = f"UCI HAR Dataset/{part}/"
            with nested.open(prefix + f"X_{part}.txt") as f:
                x = np.loadtxt(f, dtype=np.float32, ndmin=2)
            with nested.open(prefix + f"y_{part}.txt") as f:
                y = np.loadtxt(f, dtype=np.int32, ndmin=1)
    else:
        member = "isolet1+2+3+4.data.Z" if part == "train" else "isolet5.data.Z"
        raw = _uncompress(z.read(member))
        data = np.loadtxt(BytesIO(raw), delimiter=",", dtype=np.float32, ndmin=2)
        x, y = data[:, :-1], data[:, -1]

    dim, classes, train_rows, test_rows = LAYOUT[name]
    rows = train_rows if part == "train" else test_rows
    if x.shape != (rows, dim) or y.shape != (rows,):
        raise ValueError(f"Unexpected shape for {name} {part}")
    if not np.isfinite(x).all() or not np.array_equal(np.unique(y), np.arange(1, classes + 1)):
        raise ValueError(f"Invalid features or labels for {name} {part}")
    return x, y.astype(np.int32) - 1


def _features(x):
    rows, dim = x.shape
    out = np.zeros((rows, (dim // 8 + 1) * 8), dtype=np.float32)
    out[:, :dim] = np.rint(np.clip(x, -1, 1) * 7)
    out[:, dim] = 4
    return out


def _dev_mask(y):
    rng = np.random.Generator(np.random.PCG64(81000))
    mask = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        mask[indices[:len(indices) // 5]] = True
    return mask


def load(folder: Path, name: str, phase: str):
    """Return xtrain, ytrain, xval, yval. Only 'test' reads official test members."""
    if name not in SOURCE or phase not in ("dev", "test"):
        raise ValueError("Expected har or isolet, and dev or test")
    with ZipFile(archive(folder, name)) as z:
        x, y = _read(z, name, "train")
        dev = _dev_mask(y)
        if phase == "dev":
            v, labels = x[dev], y[dev]
        else:
            v, labels = _read(z, name, "test")
    order = np.random.Generator(np.random.PCG64(81001)).permutation(len(labels))
    return _features(x[~dev]), y[~dev], _features(v[order]), labels[order]
