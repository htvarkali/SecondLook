"""Dense and proxy networks for the UCI Covertype timing experiment.

J. Blackard (1998), Covertype, https://doi.org/10.24432/C50K5N, CC BY 4.0.
First occurrence per feature vector, random split and train-only scaling.
"""
import gzip
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scale"))
from network import BATCH, GRID, N, digest, margins, read, update

URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
SHA = "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"
SPLIT = 853410
FEATURES, CLASSES, NUMERIC = 54, 7, 10


def _split(rows, dev, n):
    """Keep the first label for an exact feature match, preserving file order."""
    features = np.ascontiguousarray(rows[:, :-1])
    keys = features.view(np.dtype((np.void, features.strides[0]))).ravel()
    unique = np.sort(np.unique(keys, return_index=True)[1])
    if len(unique) <= 2*n:
        raise ValueError("Not enough unique feature vectors")
    rng = np.random.Generator(np.random.PCG64(SPLIT))
    ids = unique[rng.permutation(len(unique))]
    train, development, evaluation = np.split(ids, [-2*n, -n])
    numeric = features[train, :NUMERIC].astype(np.float64)
    mean, sd = numeric.mean(axis=0), numeric.std(axis=0)
    sd[sd == 0] = 1

    def encode(indices):
        x = features[indices].astype(np.float32)
        x[:, :NUMERIC] = (features[indices, :NUMERIC] - mean) / sd
        y = rows[indices, -1].astype(np.int64) - 1
        return torch.from_numpy(x), torch.from_numpy(y)

    inputs = dict(source=SHA, cases=len(ids), train=len(train),
                  permutation=digest(ids.astype("<i8").tobytes()),
                  scaling=digest(np.array([mean, sd], dtype="<f8").tobytes()))
    return encode(train), encode(development if dev else evaluation), inputs


def dataset(path, dev):
    """Verify the archive before decoding. Never encode the other panel."""
    if path is None:
        with urllib.request.urlopen(URL, timeout=90) as response:
            raw = response.read(12_000_000)
    else:
        raw = Path(path).read_bytes()
    if digest(raw) != SHA:
        raise ValueError("Covertype archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        with archive.open("covtype.data.gz") as member:
            with gzip.GzipFile(fileobj=member) as data:
                rows = np.loadtxt(data, delimiter=",", dtype=np.int16)
    if rows.shape != (581012, FEATURES + 1) or set(rows[:, -1]) != set(range(1, CLASSES+1)):
        raise ValueError("Unexpected Covertype dimensions or labels")
    return _split(rows, dev, N)


def _network(seed, widths):
    # Seed only the CPU generator and restore its state on leaving the context.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        layers = []
        source = FEATURES
        for width in widths:
            layers.extend((nn.Linear(source, width, device="cpu", dtype=torch.float32), nn.ReLU()))
            source = width
        layers.append(nn.Linear(source, CLASSES, device="cpu", dtype=torch.float32))
        return nn.Sequential(*layers)


def _batches(seed, size, count):
    if size < count*BATCH:
        raise ValueError("Not enough training examples for disjoint batches")
    ids = np.random.default_rng(seed+421).permutation(size)[:count*BATCH]
    return torch.from_numpy(ids.reshape(count, BATCH))


def prepare(seed, size, rate):
    model = _network(seed, (1024, 1024))
    optimizer = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9, foreach=False)
    return model, optimizer, _batches(seed, size, GRID[-1])


def proxy(seed, train, panel):
    """Rank using exactly the same first 64 batches available at the first check."""
    model = _network(seed+9_020_000, (64,))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, foreach=False)
    for batch in _batches(seed, len(train[0]), GRID[0]):
        update(model, optimizer, train, batch)
    _, scores = read(model, panel, 0, len(panel[0]))
    return margins(scores, panel[1])
