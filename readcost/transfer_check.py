"""Post hoc transfer of the fixed development policies. No fitting or clock inference."""

import argparse
import json
from pathlib import Path
from fractions import Fraction
import numpy as np
import adaptive
import frontier
import subsets
from roster import layers, adaptive_forward


def report(root):
    policies = json.loads((Path(__file__).parent / "policies.json").read_bytes())
    cal = json.loads((root / "late/calibration/policy.json").read_bytes())
    diagnostic = json.loads((root / "late/diagnostic.json").read_bytes())
    records = [
        json.loads(line)
        for line in (root / "syncstudy/results/attempts.jsonl").read_bytes().splitlines()
    ]
    tasks = {}
    for d, task in enumerate(adaptive.PAIR):
        params = cal[task]
        target = params["target"]
        rules = diagnostic[task]["rule"]
        grid = rules["grid"]
        dev, test = adaptive.inputs(task, params)
        selected = [r for r in records if r["task"] == task and r["arm"] == "fast"]
        if len(selected) != 36 or len(set(r["seed"] for r in selected)) != 36:
            raise ValueError("Wrong unit of analysis")
        paths = [[z["count"] for z in row["checks"]] for row in selected]
        if sum(paths, []) != test:
            raise ValueError("Control data disagree")
        data = layers(grid, paths, target, 6000)
        diagnostics = {}
        values = {}
        for arm in ("fixed", "adaptive", "joint"):
            fit = policies[task][arm]
            p = Fraction(fit["other_ticks"], 2**32)
            details = np.zeros((len(paths), 3))
            for key, weight in (("safe", 1 - p), ("other", p)):
                cuts = frontier.caps(6000, target, grid)[1:] if arm == "joint" else rules[key]
                table = fit[key]
                stats = adaptive_forward(grid, table, paths, data, 6000)
                check = adaptive.metrics(grid, cuts, table, [test], target)[0]
                np.testing.assert_allclose(stats.sum(axis=0), check, atol=1e-6, rtol=1e-9)
                details += float(weight) * stats
            v = details @ np.array([1.0, -250.0, -6000.0])
            values[arm] = v
            saved, reads, misses = map(float, details.sum(axis=0))
            diagnostics[arm] = dict(
                saved=saved,
                extra_reads=reads,
                expected_misses=misses,
                net=float(v.sum()),
                fee_break_even=(saved - 6000 * misses) / reads if reads > 0 else None,
            )
        first, upper, last = adaptive.PAIR[task]
        couple = [2560, 4096]
        pair = subsets.schedule(couple, [first, last], target, 3)
        pair[1][upper + 1 :] = [0] * (len(pair[1]) - upper - 1)
        pieces = adaptive_forward(couple, pair, paths, layers(couple, paths, target, 6000), 6000)
        check = adaptive.controls(task, params, [dev, test])["pair"][1]
        np.testing.assert_allclose(pieces.sum(axis=0), check, atol=1e-6, rtol=1e-9)
        values["pair"] = pieces @ np.array([1.0, -250.0, -6000.0])
        rng = np.random.default_rng(51270 + d)
        samples = rng.integers(0, len(paths), (20000, len(paths)))
        contrasts = {}
        for a, b in [
            ("adaptive", "fixed"),
            ("joint", "adaptive"),
            ("joint", "fixed"),
            ("adaptive", "pair"),
            ("joint", "pair"),
        ]:
            gap = values[a] - values[b]
            lo, hi = np.quantile(gap[samples].mean(axis=1), [0.025, 0.975])
            contrasts[a + " vs " + b] = dict(
                mean_per_start=float(gap.mean()),
                interval=[float(lo), float(hi)],
                wins=int(np.sum(gap > 1e-6)),
                losses=int(np.sum(gap < -1e-6)),
                ties=int(np.sum(abs(gap) <= 1e-6)),
            )
        tasks[task] = dict(
            starts=len(paths), checks=len(test), arms=diagnostics, contrasts=contrasts
        )
    return tasks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = report(args.root)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
