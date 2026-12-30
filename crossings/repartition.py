"""Repartition fixed CIFAR correctness records without retraining or resampling starts."""

from numbers import Integral

import numpy as np

TASKS = (("cifar10", 10), ("cifar100", 100))
MODELS = ("plain", "residual")
PANEL, CHECKS, STARTS = 1000, 17, 16


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _unpack(row, label):
    """Decode the 17 big-endian packed correctness vectors in their original order."""
    codes = row.get(label + "_bits")
    counts = row.get(label + "_hits")
    for seq in (codes, counts):
        if not isinstance(seq, (list, tuple)) or len(seq) != CHECKS:
            raise ValueError(f"Expected {CHECKS} checks for panel {label}")
    if any(not isinstance(code, str) or len(code) != PANEL // 4 for code in codes):
        raise ValueError("Incorrect packed vector length")
    packed = bytes.fromhex("".join(codes))
    if len(packed) != CHECKS * PANEL // 8:
        raise ValueError("Invalid packed correctness data")
    values = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="big")
    values = values.reshape(CHECKS, PANEL)
    if any(not _integer(c) for c in counts) or not np.array_equal(values.sum(axis=1), counts):
        raise ValueError(f"Recorded counts disagree with panel {label} bits")
    return values


def _prepare(rows, seed):
    if len(rows) != 2 * len(MODELS) * STARTS or any(not isinstance(r, dict) for r in rows):
        raise ValueError("Expected all 64 recorded starts")
    seeds = [r.get("seed") for r in rows]
    if any(not _integer(s) for s in seeds) or len(set(seeds)) != len(rows):
        raise ValueError("Every start must have a unique integer seed")
    for task_index, (task, classes) in enumerate(TASKS):
        ids = [i for i, row in enumerate(rows) if row.get("task") == task]
        for model in MODELS:
            if sum(rows[i].get("model") == model for i in ids) != STARTS:
                raise ValueError(f"Expected {STARTS} starts for {task} {model}")
        split = rows[ids[0]].get("split_sha256")
        if any(rows[i].get("split_sha256") != split for i in ids):
            raise ValueError(f"Inconsistent original partitions for {task}")

        m = PANEL // classes
        panels = np.stack([[_unpack(rows[i], label) for label in ("a", "b")] for i in ids])
        # Arrange each class as original A then original B. An image's column of
        # predictions across every start and check always moves as one unit.
        cube = panels.reshape(len(ids), 2, CHECKS, classes, m)
        pooled = cube.transpose(3, 1, 4, 0, 2).reshape(2 * PANEL, len(ids), CHECKS)
        totals = pooled.sum(axis=0, dtype=np.int32)
        rng = np.random.Generator(np.random.PCG64(seed + task_index))
        yield ids, m, pooled, totals, rng


def draw_panels(rows, draws=256, seed=263119):
    """Yield lists in input order, replacing A/B counts and omitting packed bits.

    Each task has its own PCG64 stream. Within each class a uniform permutation
    assigns half the original pool to A and the complementary half to B.
    Unchanged metadata, including timing and split digests, describes the
    original runs. Treat shared metadata as read-only.
    """
    if not _integer(draws) or draws <= 0 or not _integer(seed) or seed < 0:
        raise ValueError("Expected a positive number of draws and a nonnegative integer seed")
    rows = list(rows)
    tasks = list(_prepare(rows, int(seed)))
    base = [{k: v for k, v in row.items() if not k.endswith("_bits")} for row in rows]
    for _ in range(draws):
        output = [dict(row) for row in base]
        for ids, m, pooled, totals, rng in tasks:
            chosen = np.concatenate(
                [start + rng.permutation(2 * m)[:m] for start in range(0, 2 * PANEL, 2 * m)]
            )
            a = pooled[chosen].sum(axis=0, dtype=np.int32)
            b = totals - a
            for i, counts_a, counts_b in zip(ids, a.tolist(), b.tolist()):
                output[i].update(a_hits=counts_a, b_hits=counts_b)
        yield output
