"""Post hoc control. Optimize stopping on each fixed read schedule using development only.

A mask specifies the prefix order before the checkpoint begins. Each visited
state can finish, reject if eligible, or pay for its next selected prefix. A
policy cannot jump over an intervening selected prefix. Disabled rejection
boundaries remain available for gathering information. Every nonempty mask
permits immediate full verification at zero observations.
"""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import gammaln

FEE, PENALTY = 250, 6000
TOL = 1e-6
PARTS = ("safe", "other")


def net(values, fee=FEE, penalty=PENALTY):
    return values[..., 0] - fee * values[..., 1] - penalty * values[..., 2]


def optimize(grid, cuts, paths, target, fee, penalty, size=6000):
    """Return totals [mask, split, statistic] and actions indexed by suffix mask.

    Statistic order is failure images saved, net extra reads, and missed hits.
    Only split zero determines any action. All other splits follow that policy.
    """
    from jump import _bridge, _design, _masses

    if not paths or not all(np.isfinite(x) for x in (fee, penalty)) or not 0 <= fee <= penalty:
        raise ValueError("Missing splits or invalid prices")
    if len(grid) > 11:
        raise ValueError("This audit supports at most eleven boundaries")
    labels = []
    for path in paths:
        n, cut, k, freq = _design(grid, cuts, path, target, size)
        labels.append((k, freq))
    if not grid:
        return np.zeros((1, len(paths), 3)), [np.zeros(1, dtype=np.int8)]
    logfact = gammaln(np.arange(n[-1] + 1) + 1.0)
    actions = [None] * len(n)
    future = None
    for i in range(len(grid), 0, -1):
        x = np.arange(min(target, n[i] + 1))
        fail, hit = np.asarray(
            [_masses(size, target, n[i], x, k, freq) for k, freq in labels]
        ).transpose(1, 2, 0)
        mass = fail + hit
        if future is None:
            projected = np.zeros((len(x), 1, len(paths), 3))
        else:
            bridge = _bridge(n[i], n[i + 1], len(x), len(future), logfact)
            projected = (bridge @ future.reshape(len(future), -1)).reshape(
                len(x), -1, len(paths), 3
            )
        # The least significant bit now denotes the current prefix. Unselected
        # prefixes only transport the future, with no new data-dependent action.
        future = np.empty((len(x), projected.shape[1] * 2, len(paths), 3))
        future[:, ::2] = projected
        selected = future[:, 1::2]
        selected[:] = projected
        selected[:, :, :, 1] += mass[:, None, :]
        # Early rejection displaces the mandatory final read. The earlier
        # action or initial choice already pays for entry to this stage.
        reject = np.stack(((size - n[i]) * fail, -mass, hit), axis=-1)
        stop = net(reject[:, 0], fee, penalty)
        stop[x > cut[i]] = -np.inf
        buy = net(selected[:, :, 0], fee, penalty)
        buy[:, 0] = -np.inf  # no later stage in this suffix
        # Ties favor buying, then finishing. Absent states finish directly.
        choice = np.where(
            buy >= np.maximum(0.0, stop[:, None]), 1, np.where(stop[:, None] > 0.0, -1, 0)
        ).astype(np.int8)
        choice[mass[:, 0] == 0] = 0
        np.copyto(selected, reject[:, None], where=(choice == -1)[:, :, None, None])
        selected[choice == 0] = 0
        actions[i] = choice

    totals = future.sum(axis=0)
    totals[1:, :, 1] += np.asarray([len(path) for path in paths])
    start = net(totals[:, 0], fee, penalty) >= 0
    start[0] = False
    if not len(paths[0]):
        start[:] = False
    totals[~start] = 0
    actions[0] = start.astype(np.int8)
    return totals, actions


def expand(grid, target, mask, actions):
    """Turn one fitted suffix table into a policy for the individual evaluator."""
    if not 0 <= mask < 1 << len(grid):
        raise ValueError("Invalid mask")
    rows = [[0] * min(target, n + 1) for n in [0, *grid]]
    selected = [i + 1 for i in range(len(grid)) if mask & (1 << i)]
    if actions[0][mask]:
        rows[0][0] = selected[0]
    for i, j in zip(selected, selected[1:] + [0]):
        a = actions[i][:, mask >> i]
        rows[i] = np.where(a > 0, j, a).tolist()
    return rows


def _details(values):
    return dict(
        zip(
            ("saved", "extra_reads", "misses", "net"),
            map(float, (*values, net(values))),
            strict=True,
        )
    )


def compare_component(grid, cuts, paths, target, size=6000):
    import jump
    import subsets

    totals, actions = optimize(grid, cuts, paths, target, FEE, PENALTY, size)
    values = net(totals)
    picked = int(np.argmax(values[:, 0]))
    policy = expand(grid, target, picked, actions)
    original = subsets.scores(grid, cuts, paths[0], target, size)
    # The older enumerator deletes disabled stages. Compare it with the same
    # active mask here, since reading a disabled stage now incurs its full fee.
    enabled = sum(1 << i for i, c in enumerate(cuts) if c >= 0)
    canonical = np.arange(len(totals)) & enabled
    if np.any(values[canonical, 0] < net(original) - TOL):
        raise ValueError("Original active mask outscored optimized stopping in development")
    adaptive = jump.fit(grid, cuts, paths[0], target, FEE, PENALTY, size=size)

    def score(rule):
        return np.array(
            [
                list(jump.evaluate(grid, cuts, rule, path, target, size=size).values())
                for path in paths
            ]
        )

    checked = score(policy)
    np.testing.assert_allclose(totals[picked], checked, atol=1e-7, rtol=1e-10)
    adaptive_stats = score(adaptive)
    if net(adaptive_stats[0]) < values[picked, 0] - TOL:
        raise ValueError("Fitted adaptive score below feasible fixed schedule")
    oracle = int(np.argmax(values[:, 1]))
    gap = net(adaptive_stats[1]) - values[:, 1]
    info = {
        "masks": len(totals),
        "development_mask": picked,
        "selected_lengths": [length for i, length in enumerate(grid) if picked & (1 << i)],
        "first_length": grid[policy[0][0] - 1] if policy[0][0] else 0,
        "selected_dev": _details(totals[picked, 0]),
        "selected_control": _details(totals[picked, 1]),
        "adaptive_dev": _details(adaptive_stats[0]),
        "adaptive_control": _details(adaptive_stats[1]),
        "hindsight_mask": oracle,
        "hindsight_control": _details(totals[oracle, 1]),
        "adaptive_wins": int(np.sum(gap > TOL)),
        "adaptive_ties": int(np.sum(np.abs(gap) <= TOL)),
        "adaptive_losses": int(np.sum(gap < -TOL)),
        "dev_net_by_mask": values[:, 0].tolist(),
        "control_net_by_mask": values[:, 1].tolist(),
    }
    return info, totals[picked], adaptive_stats, totals[oracle, 1]


def run(root, out):
    root, out = Path(root).resolve(), Path(out)
    if out.exists():
        raise FileExistsError("Use a new output file")
    sys.path[:0] = [str(root / "syncstudy"), str(root / "late")]
    try:
        import adaptive
        from optimizer import risk
    finally:
        del sys.path[:2]
    if adaptive.BASE != root / "syncstudy" or adaptive.PRICES[0] != (FEE, PENALTY):
        raise ValueError("Unexpected input root or primary prices")
    params = json.loads((root / "late/calibration/policy.json").read_bytes())
    rules = json.loads((root / "late/diagnostic.json").read_bytes())
    result = {
        "scope": "Post hoc modeled comparison on reused paths. Hindsight only selects a mask among development-fitted policies.",
        "unit": "Image equivalents over all retained checks",
        "extra_read_price": FEE,
        "miss_price": PENALTY,
        "tolerance": TOL,
        "component_order": list(PARTS),
        "tasks": {},
    }
    for task in adaptive.PAIR:
        paths = adaptive.inputs(task, params[task])
        target = params[task]["target"]
        rule = rules[task]["rule"]
        grid = rule["grid"]
        prob = Fraction(rule["other_ticks"], rule["ticks"])
        weights = (1 - prob, prob)
        bound = sum(
            p * risk(6000, target, grid, rule[name]) for p, name in zip(weights, PARTS, strict=True)
        )
        if len(grid) != 11 or not 0 <= prob <= 1 or bound > Fraction(1, 100):
            raise ValueError("Invalid certified grid")
        components = {}
        fixed = np.zeros((2, 3))
        jumps = np.zeros((2, 3))
        hindsight = np.zeros(3)
        for p, name in zip(weights, PARTS, strict=True):
            info, chosen, unrestricted, oracle = compare_component(grid, rule[name], paths, target)
            components[name] = info
            fixed += float(p) * chosen
            jumps += float(p) * unrestricted
            hindsight += float(p) * oracle
        result["tasks"][task] = {
            "components": components,
            "other_probability": float(prob),
            "development_masks": [v["development_mask"] for v in components.values()],
            "fixed_dev": _details(fixed[0]),
            "fixed_control": _details(fixed[1]),
            "adaptive_dev": _details(jumps[0]),
            "adaptive_control": _details(jumps[1]),
            "hindsight_control": _details(hindsight),
            "adaptive_minus_fixed_control": float(net(jumps[1]) - net(fixed[1])),
            "adaptive_minus_hindsight_control": float(net(jumps[1]) - net(hindsight)),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = run(args.root, args.out)
    for name, row in report["tasks"].items():
        print(
            name,
            row["development_masks"],
            row["adaptive_minus_fixed_control"],
            row["adaptive_minus_hindsight_control"],
        )
