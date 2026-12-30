"""Post hoc check of all fixed masks and the adaptive policy at probe 5's primary prices.

Run with python -B roster.py REPOSITORY NEW_OUTPUT_DIRECTORY. No new training.
The hindsight choice is deliberately optimistic. It is outside the probe decision.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

INDEX = ("safe", "other")
PRICES = (250, 6000)
WEIGHTS = np.array([1.0, -PRICES[0], -PRICES[1]])
TOL = 1e-6


def _choose(n, high):
    coeff = [1]
    for k in range(1, min(n, high) + 1):
        coeff.append(coeff[-1] * (n - k + 1) // k)
    return coeff


def _prefix(early, late, labels, target):
    """P(X_early=x | X_late=y). Divide exact integer coefficients once per cell."""
    width = min(target, early + 1)
    result = np.zeros((len(labels), width))
    total = _choose(late, max(labels))
    left = _choose(early, width - 1)
    gap = _choose(late - early, max(labels))
    for i, y in enumerate(labels):
        denom = total[y]
        for x in range(max(0, y - len(gap) + 1), min(width, y + 1)):
            result[i, x] = left[x] * gap[y - x] / denom
    return result


def layers(grid, paths, target, size):
    """Precompute forward transitions conditional on the current count and marginal masses."""
    labels = sorted(set().union(*paths))
    hist = [Counter(path) for path in paths]
    counts = np.array([[freq[k] for k in labels] for freq in hist])
    hit = np.array(labels) >= target
    previous = 0
    result = []
    for length in grid:
        bridge = _prefix(previous, length, range(min(target, length + 1)), target)
        marg = _prefix(length, size, labels, target)
        fail_mass = (counts * ~hit) @ marg
        hit_mass = (counts * hit) @ marg
        result.append((bridge, fail_mass, hit_mass))
        previous = length
    return result


def fixed_forward(grid, cuts, paths, data, size):
    """Return [split, mask, metric] using prefix survival, in contrast to suffix optimization.

    If the last selected cutoff is c, any trajectory whose count now exceeds c
    can neither reject nor buy another read. Therefore, at every count y <= c
    the conditional probability of reaching the next read is determined entirely
    by earlier crossings. It can be shared by all masks with the same prefix.
    """
    masks = np.arange(1 << len(grid))
    enabled = sum(1 << i for i, cut in enumerate(cuts) if cut >= 0)
    active = masks & enabled
    last = np.array([cuts[int(mask).bit_length() - 1] if mask else -1 for mask in active])
    stats = np.zeros((len(paths), len(masks), 3))
    stats[:, active > 0, 1] = np.array([len(path) for path in paths])[:, None]
    survival = np.ones((1, 1))
    for i, (length, cut, (bridge, fail, hit)) in enumerate(zip(grid, cuts, data, strict=True)):
        bit = 1 << i
        before = bridge @ survival
        after = before.copy()
        after[: cut + 1] = 0
        if cut >= 0:
            chosen = masks[(active & bit) > 0]
            earlier = chosen & (bit - 1)
            first_cross = before - after
            rejected = fail @ first_cross
            missed = hit @ first_cross
            stats[:, chosen, 0] += (size - length) * rejected[:, earlier]
            stats[:, chosen, 1] -= (rejected + missed)[:, earlier]
            stats[:, chosen, 2] += missed[:, earlier]
            # A later read is bought only when the next rejection is still
            # possible somewhere in the selected suffix.
            later = chosen[active[chosen] >= bit * 2]
            for bound in np.unique(last[later]):
                group = later[last[later] == bound]
                reach = (fail + hit)[:, : bound + 1] @ after[: bound + 1]
                stats[:, group, 1] += reach[:, group & (bit - 1)]
        survival = np.concatenate((before, after), axis=1)
    return active, stats


def adaptive_forward(grid, policy, paths, data, size):
    """Propagate the read destination at each count without calling the optimizer."""
    stats = np.zeros((len(paths), 3))
    first = policy[0][0]
    if not first:
        return stats
    stats[:, 1] = [len(path) for path in paths]
    pending = np.zeros((1, len(grid) + 1))
    pending[0, first] = 1.0
    for i, (length, (bridge, fail, hit)) in enumerate(zip(grid, data, strict=True), 1):
        pending = bridge @ pending
        current = pending[:, i].copy()
        pending[:, i] = 0
        choice = np.array(policy[i])
        reject = current * (choice < 0)
        stats[:, 0] += (size - length) * (fail @ reject)
        stats[:, 1] -= (fail + hit) @ reject
        stats[:, 2] += hit @ reject
        buy = np.flatnonzero(choice > 0)
        stats[:, 1] += (fail + hit)[:, buy] @ current[buy]
        pending[buy, choice[buy]] += current[buy]
    return stats


def _match(left, right):
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite output")
    np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-7)
    diff = float(np.max(np.abs((left - right) @ WEIGHTS)))
    if diff > TOL:
        raise ValueError("Forward and backward net values disagree")
    return diff


def _component(grid, cuts, paths, target, data, jump, subsets, size):
    # Fit before consulting the control split in either implementation.
    dev = subsets.scores(grid, cuts, paths[0], target, size)
    selected = int(np.argmax(dev @ WEIGHTS))
    policy = jump.fit(grid, cuts, paths[0], target, *PRICES, size=size)
    fixed = np.stack((dev, subsets.scores(grid, cuts, paths[1], target, size)))
    adaptive = np.array(
        [list(jump.evaluate(grid, cuts, policy, path, target, size).values()) for path in paths]
    )
    active, check = fixed_forward(grid, cuts, paths, data, size)
    fixed_error = _match(fixed, check)
    adaptive_error = _match(adaptive, adaptive_forward(grid, policy, paths, data, size))
    net = fixed @ WEIGHTS
    adaptive_net = adaptive @ WEIGHTS
    if adaptive_net[0] < np.max(net[0]) - TOL:
        raise ValueError("Adaptive development optimum below feasible fixed score")
    best = int(np.argmax(net[1]))
    reduced = np.unique(active)
    gap = adaptive_net[1] - net[1, reduced]
    result = {
        "masks": len(active),
        "distinct_active_masks": len(reduced),
        "development_pick": selected,
        "hindsight_pick": best,
        "first_adaptive_length": grid[policy[0][0] - 1] if policy[0][0] else 0,
        "development_pick_control_net": float(net[1, selected]),
        "hindsight_pick_control_net": float(net[1, best]),
        "adaptive_control_net": float(adaptive_net[1]),
        "adaptive_wins_distinct": int(np.sum(gap > TOL)),
        "adaptive_ties_distinct": int(np.sum(np.abs(gap) <= TOL)),
        "adaptive_losses_distinct": int(np.sum(gap < -TOL)),
        "max_fixed_forward_abs_error": fixed_error,
        "max_adaptive_forward_abs_error": adaptive_error,
    }
    return result, active, net, adaptive_net


def _mixture(parts, weights):
    """Contrast component-specific choices with a common mask and a hindsight upper envelope."""
    weighted = sum(w * part[2] for w, part in zip(weights, parts, strict=True))
    ad = sum(w * part[3] for w, part in zip(weights, parts, strict=True))
    dev = [part[0]["development_pick"] for part in parts]
    best = [part[0]["hindsight_pick"] for part in parts]
    test = [part[2][1] for part in parts]
    primary = sum(w * col[m] for w, col, m in zip(weights, test, dev, strict=True))
    oracle = sum(w * col[m] for w, col, m in zip(weights, test, best, strict=True))
    # All combinations of two possibly different masks, one per component.
    # Sorted search avoids allocating a 2,048 x 2,048 matrix.
    left, right = [w * col for w, col in zip(weights, test, strict=True)]
    right = np.sort(right)
    wins = int(np.searchsorted(right, ad[1] - TOL - left, side="left").sum())
    losses = int((len(right) - np.searchsorted(right, ad[1] + TOL - left, side="right")).sum())
    pairs = len(left) * len(right)
    return {
        "development_masks": dev,
        "hindsight_masks": best,
        "development_choice_control_net": float(primary),
        "hindsight_control_net": float(oracle),
        "adaptive_control_net": float(ad[1]),
        "adaptive_minus_development_choice": float(ad[1] - primary),
        "adaptive_minus_hindsight": float(ad[1] - oracle),
        "best_shared_mask_hindsight": int(np.argmax(weighted[1])),
        "best_shared_hindsight_control_net": float(np.max(weighted[1])),
        "mask_pairs_including_duplicates": pairs,
        "adaptive_wins_pairs": wins,
        "adaptive_ties_pairs": pairs - wins - losses,
        "adaptive_losses_pairs": losses,
    }


def run(root, out):
    """Write roster.csv and summary.json to a new or empty directory. Return the summary."""
    root, out = Path(root).resolve(), Path(out)
    sys.path[:0] = [str(root / "syncstudy"), str(root / "late")]
    try:
        import adaptive
        import jump
        import subsets
        from optimizer import risk
    finally:
        del sys.path[:2]
    if adaptive.BASE != root / "syncstudy" or adaptive.PRICES[0] != PRICES:
        raise ValueError("Use the approved probe 5 sources and prices")
    params = json.loads((root / "late/calibration/policy.json").read_bytes())
    rules = json.loads((root / "late/diagnostic.json").read_bytes())
    summary = {
        "scope": "Post hoc fixed-path sensitivity only. No observed runtime or new training.",
        "extra_read_price": PRICES[0],
        "miss_price": PRICES[1],
        "units": "Net image equivalents per split, aggregated across all retained checks.",
        "tolerance": TOL,
        "component_order": list(INDEX),
        "tasks": {},
    }
    rows = []
    for task in adaptive.PAIR:
        design = rules[task]["rule"]
        grid, target = design["grid"], params[task]["target"]
        if len(grid) != 11:
            raise ValueError("Expected eleven levels")
        paths = adaptive.inputs(task, params[task])
        data = layers(grid, paths, target, 6000)
        p = Fraction(design["other_ticks"], design["ticks"])
        weights = (1 - p, p)
        bound = sum(w * risk(6000, target, grid, design[name]) for w, name in zip(weights, INDEX))
        if not 0 <= p <= 1 or bound > Fraction(1, 100):
            raise ValueError("Uncertified randomized envelope")
        parts = []
        for name in INDEX:
            part = _component(grid, design[name], paths, target, data, jump, subsets, 6000)
            parts.append(part)
            desc, active, net, ad = part
            for mask, effective in enumerate(active):
                rows.append(
                    (
                        task,
                        name,
                        mask,
                        int(effective),
                        *(f"{v:.9f}" for v in (net[0, mask], net[1, mask], ad[1] - net[1, mask])),
                        int(mask == desc["development_pick"]),
                        int(mask == desc["hindsight_pick"]),
                    )
                )
        summary["tasks"][task] = {
            "development_checks": len(paths[0]),
            "control_checks": len(paths[1]),
            "other_probability": float(p),
            "full_envelope_risk_at_target": float(bound),
            "components": dict(zip(INDEX, (part[0] for part in parts), strict=True)),
            "mixture": _mixture(parts, tuple(map(float, weights))),
        }
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("roster.csv", "summary.json")):
        raise FileExistsError("Use a fresh output location")
    with (out / "roster.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "component",
                "mask",
                "active_mask",
                "dev_net",
                "control_net",
                "adaptive_minus_mask_control",
                "dev_best",
                "hindsight_best",
            ]
        )
        writer.writerows(rows)
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.out), indent=2))
