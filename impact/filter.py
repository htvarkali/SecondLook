"""Fast single-prefix predictions and conservative acquisition certificates.

Each bit denotes a fitted leaf. Intersecting the masks for all known splits
retains the actual leaf in each tree, even when the four acquired features
are unknown. The mean of per-tree extrema thus bounds the paid margin for
every finite completion. Different trees can choose incompatible completions
in this bound, which only weakens the check. Full point prediction uses the
same representation with every input known.
"""
from bisect import bisect_left

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from diagnostics.policies.policy import CUTS, T


def _intervals(tree, known, node=0, box=None):
    """Project each path onto (open, closed] intervals of known features."""
    if box is None:
        box = {}
    f = int(tree.feature[node])
    if f < 0:
        yield node, box
        return
    left = right = box
    if f < known:
        lo, hi = box.get(f, (-np.inf, np.inf))
        v = float(tree.threshold[node])
        left = {**box, f: (lo, min(v, hi))}
        right = {**box, f: (max(v, lo), hi)}
    yield from _intervals(tree, known, tree.children_left[node], left)
    yield from _intervals(tree, known, tree.children_right[node], right)


def _compile(model, known):
    """Index reachable leaf sets by input coordinate and threshold rank."""
    if not isinstance(model, RandomForestRegressor) or model.n_jobs != 1:
        raise ValueError("expected a frozen single-job regression forest")
    events = [{} for _ in range(known)]
    starts, leaves = [], []
    for est in model.estimators_:
        tree = est.tree_
        starts.append(len(leaves))
        for node, box in _intervals(tree, known):
            bit = 1 << len(leaves)
            leaves.append(tree.value[node, :, 0])
            for f, (lo, hi) in box.items():
                if not lo < hi:
                    raise ValueError("inconsistent tree split")
                # Initially absent if bounded below. Toggle on above lo
                # and off above hi. Each path has one interval per feature.
                if lo != -np.inf:
                    events[f][-np.inf] = events[f].get(-np.inf, 0) | bit
                    events[f][lo] = events[f].get(lo, 0) | bit
                if hi != np.inf:
                    events[f][hi] = events[f].get(hi, 0) | bit

    count = len(leaves)
    size = (count+7)//8
    all_bits = (1 << count)-1
    lookup = []
    for f, changes in enumerate(events):
        if not changes:
            continue
        masks = [all_bits ^ changes.pop(-np.inf, 0)]
        cuts = sorted(changes)
        for cut in cuts:
            masks.append(masks[-1] ^ changes[cut])
        lookup.append((f, cuts, masks))

    def reachable(prefix):
        # sklearn converts inputs to float32 before comparing to double cuts.
        x = np.asarray(prefix, dtype=np.float32)
        if x.shape != (known,) or not np.isfinite(x).all():
            raise ValueError(f"expected {known} finite float32 features")
        live = all_bits
        values = x.tolist()
        for f, cuts, masks in lookup:
            live &= masks[bisect_left(cuts, values[f])]
        packed = np.frombuffer(live.to_bytes(size, "little"), dtype=np.uint8)
        return np.unpackbits(packed, count=count, bitorder="little").view(np.bool_)

    return np.asarray(starts, dtype=np.intp), np.asarray(leaves), reachable


def build_point(model):
    """Compile the same single-row inference backend for all decision rules."""
    starts, leaves, reachable = _compile(model, model.n_features_in_)
    n = len(starts)

    def predict(x):
        rows = leaves[reachable(x)]  # one leaf per tree in the original order
        if len(rows) != n:
            raise ArithmeticError("unexpected leaf count")
        return np.add.accumulate(rows, axis=0)[-1] / n

    return predict


def build(policy):
    """Compile once per frozen fit. Return +1 keep, -1 stop or 0 acquire."""
    if policy.price is None:
        return lambda cheap: 0  # fallback gate never buys
    price = float(policy.price)
    width = policy.cutoff - T
    j = tuple(CUTS).index(policy.cutoff)
    model = policy.base.models["TimeRich"]
    n = len(model.estimators_)
    if not (0 < price <= 1e6 and 1 <= n <= 1024 and model.n_features_in_ == 28
            and model.n_outputs_ == 2*len(CUTS)):
        raise ValueError("unsupported paid forest")
    starts, leaves, reachable = _compile(model, 24)
    if not np.all((leaves >= 0) & (leaves <= 1+1e-13)):
        raise ValueError("invalid leaf output")
    scores = price*leaves[:, j] - width*leaves[:, len(CUTS)+j]
    # With <=1024 trees and outputs in [0,1+1e-13], the combined binary64
    # errors on the two mean margins are < 1e-12*(price+width).
    # Use a larger guard and abstain on ties or near-zero margins.
    guard = n * max(1e-9, 2e-12*(price+width))

    def decide(cheap):
        keep = reachable(cheap)
        lower = np.minimum.reduceat(np.where(keep, scores, np.inf), starts).sum()
        if lower > guard:
            return 1
        upper = np.maximum.reduceat(np.where(keep, scores, -np.inf), starts).sum()
        return -1 if upper < -guard else 0

    return decide
