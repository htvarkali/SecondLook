"""Compute validation work from dense logits without rerunning the learner."""
from operator import index

import numpy as np


BATCH = 8
HIDDEN = 128
ON_DEMAND = 128  # Reserved horizon in floor8.py.


class Trace:
    """Share predictions and margin orders across policies on one dense replay.

    Keep the original scores unchanged while using the trace. The first axis
    contains every update, even when a policy checks only every fourth step.
    """

    def __init__(self, scores, labels):
        scores = np.asarray(scores)
        labels = np.asarray(labels)
        if scores.ndim != 3 or not np.isfinite(scores).all():
            raise ValueError("expected a complete finite score trace")
        steps, n, classes = scores.shape
        if not (steps and n and classes >= 2):
            raise ValueError("empty panel, empty trace or too few classes")
        if (labels.shape != (n,) or labels.dtype.kind not in "iu"
                or labels.min() < 0 or labels.max() >= classes):
            raise ValueError("invalid class labels")
        self.scores = scores
        self.labels = labels.copy()
        self.wrong = scores.argmax(axis=2) != labels
        self.correct = n - self.wrong.sum(axis=1)
        self._orders = {}

    def order(self, step):
        """Ascending true-class margin, breaking ties by original row index."""
        if step not in self._orders:
            panel = self.scores[step - 1].astype(np.float64, copy=True)
            targets = np.arange(len(self.labels)), self.labels
            truth = panel[targets]
            panel[targets] = -np.inf
            margin = truth - panel.max(axis=1)
            self._orders[step] = np.argsort(margin, kind="stable")
        return self._orders[step]


def price(scores, labels, goal, stride, cfg, full, d):
    """Price one policy from a dense array or a reusable Trace(scores, labels).

    cfg is (tile rows, Gram horizon, ranking update). d is the padded input
    width. Purchases count rows in new Gram calls, pairs count dot products.
    """
    trace = scores if isinstance(scores, Trace) else Trace(scores, labels)
    if not np.array_equal(labels, trace.labels):
        raise ValueError("labels differ from those used to prepare the trace")
    steps, n = trace.wrong.shape
    goal, stride, d = map(index, (goal, stride, d))
    block, horizon, rank = map(index, cfg)
    if not (1 <= stride <= steps and 1 <= goal <= n + 1 and d > 0
            and block >= 0 and 0 <= horizon <= ON_DEMAND
            and 0 <= rank <= steps and rank % stride == 0):
        raise ValueError("invalid validation policy or dimensions")
    block = min(block or n, n)
    last = [0] * ((n + block - 1) // block)
    origin = [0] * len(last)
    order = slice(None)
    seen = dense = pairs = propagated = purchases = tiles = sorted_rows = 0
    hit = correct = 0

    for t in range(stride, steps + 1, stride):
        total = int(trace.correct[t - 1])
        rows = n
        if total < goal and not full and t != rank and block < n:
            # Even an impossible target (n+1) requires visiting one tile.
            errors = trace.wrong[t - 1, order]
            decisive = int(np.flatnonzero(errors)[n - goal]) if goal <= n else 0
            rows = min(n, (decisive // block + 1) * block)
        seen += rows
        for k, begin in enumerate(range(0, rows, block)):
            tiles += 1
            size = min(block, n - begin)
            lag = (t - last[k]) * BATCH
            if (not last[k] or lag > horizon * BATCH
                    or lag * (d + HIDDEN) >= d * HIDDEN):
                dense += size
            else:
                propagated += size * lag
                if horizon == ON_DEMAND:
                    purchases += size
                    pairs += size * lag
                elif not origin[k] or t > origin[k] + horizon:
                    origin[k] = last[k]
                    purchases += size
                    pairs += size * BATCH * min(horizon, steps - origin[k])
            last[k] = t

        if total >= goal:
            hit, correct = t, total
            break
        if t == rank and t < steps:
            # All tiles were refreshed. Permuting the cache preserves the
            # common last update but invalidates previously bought products.
            order = trace.order(t)
            origin = [0] * len(last)
            sorted_rows = n

    return dict(seen=seen, dense=dense, pairs=pairs, propagated=propagated,
                hit=hit, correct=correct, purchases=purchases, tiles=tiles,
                sorted_rows=sorted_rows)
