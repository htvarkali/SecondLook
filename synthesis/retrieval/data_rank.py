"""Prepare implicit MovieLens 1M sequences for rank validation.

GroupLens, https://grouplens.org/datasets/movielens/1m/
Harper and Konstan (2015), The MovieLens Datasets: History and Context,
https://doi.org/10.1145/2827872. Keep the archive and interaction rows local.
"""
from hashlib import sha256
from io import BytesIO
from operator import index
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SHA = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
SPLIT = 617040


def _digest(rows):
    return sha256(rows.astype("<i4", copy=False).tobytes()).hexdigest()


def _split(rows, development):
    """Rows are (user ID, movie ID, stars, timestamp). IDs map in ascending order."""
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu":
        raise ValueError("Expected four integer columns")
    if (rows[:, :2] <= 0).any() or (rows[:, 2] < 1).any() or (rows[:, 2] > 5).any():
        raise ValueError("Invalid user, movie or rating")
    users, u = np.unique(rows[:, 0], return_inverse=True)
    movies, i = np.unique(rows[:, 1], return_inverse=True)
    positive = rows[:, 2] >= 4
    u, i, stamp = u[positive], i[positive], rows[positive, 3]
    counts = np.bincount(u, minlength=len(users))
    eligible = np.flatnonzero(counts >= 10)
    if len(eligible) < 3:
        raise ValueError("Need at least three eligible users for a split")

    # Last in this lexicographic order wins timestamp ties by largest movie ID.
    order = np.lexsort((i, stamp, u))
    last = order[np.cumsum(counts)[eligible] - 1]
    train = np.ones(len(u), dtype=bool)
    train[last] = False
    idx = np.lexsort((i[train], u[train]))
    pairs = np.column_stack((u[train], i[train]))[idx].astype(np.int32)
    seen = np.zeros((len(users), len(movies)), dtype=np.uint8)
    seen[pairs[:, 0], pairs[:, 1]] = 1
    if int(seen.sum()) != len(pairs) or seen[eligible, i[last]].any():
        raise ValueError("Repeated user/movie positive")

    permutation = np.random.Generator(np.random.PCG64(SPLIT)).permutation(len(last))
    cut = len(last) // 3
    chosen = permutation[:cut] if development else permutation[cut:]
    queries = np.column_stack((eligible[chosen], i[last[chosen]])).astype(np.int32)
    # Only counts and aggregate fingerprints go into the public receipts.
    # Both phases share the digest of the full query pool in split order.
    meta = dict(n_users=len(users), n_items=len(movies), ratings=len(rows),
                positives=len(u), training=len(pairs), development=cut,
                evaluation=len(last)-cut, split_seed=SPLIT,
                pairs_sha256=_digest(pairs), permutation_sha256=_digest(permutation),
                queries_sha256=_digest(np.column_stack((eligible, i[last]))[permutation]))
    return dict(n_users=len(users), n_items=len(movies), pairs=pairs, seen=seen,
                queries=queries, meta=meta)


def load(path, development):
    """Verify the local zip before reading ratings. No extraction or network I/O."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected MovieLens 1M archive digest")
    with ZipFile(BytesIO(raw)) as archive:
        payload = archive.read("ml-1m/ratings.dat")
    rows = np.fromstring(payload.replace(b"::", b" "), dtype=np.int32, sep=" ")
    if rows.size != 1_000_209 * 4:
        raise ValueError("Unexpected MovieLens 1M ratings count")
    data = _split(rows.reshape(-1, 4), development)
    data["meta"]["archive_sha256"] = SHA
    return data


def triples(data, seed, count):
    """Shuffled passes and uniform nontraining movies, including possible holdouts.

    One PCG64 stream handles positive order. Independent streams for each
    rejection round keep every earlier triple identical if the horizon grows.
    """
    seed, count = index(seed), index(count)
    pairs, seen = data["pairs"], data["seen"]
    if seed < 0 or count < 0 or not len(pairs) or not seen.shape[1]:
        raise ValueError("Invalid seed, count or training dimensions")
    rng = np.random.Generator(np.random.PCG64(seed))
    out = np.empty((count, 3), dtype=np.int32)
    for start in range(0, count, len(pairs)):
        order = rng.permutation(len(pairs))[:count-start]
        out[start:start+len(order), :2] = pairs[order]

    # A negative is sampled independently for each occurrence of a positive.
    # Rejection conditions on training pairs only. Neither queries nor held-out
    # ratings are consulted, even for a user whose query movie is drawn.
    pending = np.arange(count)
    for attempt in range(1, 33):
        if not len(pending):
            break
        rng = np.random.Generator(np.random.PCG64([seed, attempt]))
        items = rng.integers(seen.shape[1], size=len(pending), dtype=np.int32)
        out[pending, 2] = items
        pending = pending[seen[out[pending, 0], items] != 0]
    if len(pending):
        # Rare near-saturated rows get a direct draw from the same uniform law.
        rng = np.random.Generator(np.random.PCG64([seed, 33]))
        for pos in pending:
            choices = np.flatnonzero(seen[out[pos, 0]] == 0)
            if not len(choices):
                raise ValueError("Training user has no negative movie")
            out[pos, 2] = rng.choice(choices)
    return out
