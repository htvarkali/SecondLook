"""After-the-fact diagnostic for the uniform, conditionally valid one-look class."""

import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from census import cutoff
from grid_probe import GRID
from replay_plain import audit, load_rows, policies
from scipy.stats import hypergeom


def boundary(N, t, n):
    # Reject through b-1 with probability 1, at b with probability q.
    b = cutoff(N, t, n) + 1
    below = sum(comb(n, i) * comb(N - n, t - i) for i in range(b))
    atom = comb(n, b) * comb(N - n, t - b)
    q = Fraction(comb(N, t) - 100 * below, 100 * atom)
    if not 0 <= q < 1:
        raise ArithmeticError("Invalid mixing probability")
    return b, q


def probabilities(N, t, n, counts):
    b, q = boundary(N, t, n)
    return hypergeom.cdf(b - 1, N, counts, n) + float(q) * hypergeom.pmf(b, N, counts, n)


def evaluate(prices, powers, wall):
    full = prices[0]
    stop = prices[1::2, None]
    complete = prices[2::2, None]
    # If finishing is cheaper, grant rejection probability zero.
    lower = complete - np.maximum(complete - stop, 0) * powers
    gains = 100 * np.maximum(full - lower, 0) / wall
    return gains.sum(axis=1), gains.max(axis=0).sum()


def report(rows, groups):
    if len(rows) != 552:
        raise ValueError("Expected 552 timings")
    outputs = {}
    for t, width, target in (("noisy100", 100, 486), ("tiny200", 200, 117)):
        trials = groups[t]["packed"]
        counts = np.array([z["count"] for row in trials for z in row["checks"]])
        wall = sum(r["wall_ns"] for r in trials)
        if (counts >= target).sum() != sum(r["solved"] for r in trials):
            raise ValueError("Mismatched full confirmation")
        matrix = np.zeros((12, 23))
        modes = [(6000, False)] + [(n, f) for n in GRID for f in (False, True)]
        for r in rows:
            if r["width"] != width:
                continue
            i = r["block"]
            j = modes.index((r["n"], r["finish"]))
            if not 0 <= i < 12 or matrix[i, j] or r["ns"] <= 0:
                raise ValueError("Bad timing")
            matrix[i, j] = r["ns"]
        if not matrix.all():
            raise ValueError("Incomplete benchmark")
        power = np.array([probabilities(6000, target, n, counts) for n in GRID])
        power[:, counts >= target] = 0
        fixed, oracle = evaluate(matrix.mean(axis=0), power, wall)
        omit = [
            evaluate(np.delete(matrix, i, axis=0).mean(axis=0), power, wall)[1] for i in range(12)
        ]
        outputs[t] = (fixed, oracle, omit)
    print("# Can changing the first look alone reach 5%?\n")
    print(
        "Exploratory upper bounds in percent of the packed full clock. All orders are free in the model. Each column uses the recorded complete checks from 36 plain starts and separately measured synthetic mean path prices. The oracle can choose at each checkpoint between doing a full check and using the row’s prefix. The final row permits a different prefix at each check. No oracle has been timed in training.\n"
    )
    print("| Allowed prefix | Noisy CIFAR-100 | Tiny ImageNet |")
    print("|---|---:|---:|")
    for i, n in enumerate(GRID):
        print(f"| {n} | {outputs['noisy100'][0][i]:.3f}% | {outputs['tiny200'][0][i]:.3f}% |")
    print(f"| All 11 lengths | {outputs['noisy100'][1]:.3f}% | {outputs['tiny200'][1]:.3f}% |")
    a, b = [item[2] for item in outputs.values()]
    print(
        f"| Omit one price block | {min(a):.3f} to {max(a):.3f}% | {min(b):.3f} to {max(b):.3f}% |"
    )
    print(
        "\nThe last row recomputes the 11-length ceiling after deleting each synthetic timing block, holding the observed training paths fixed. These overlapping estimates describe price sensitivity. See the [derivation and restrictions](ENVELOPE.md)."
    )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    groups, info = audit(load_rows(here / "results"), policies())
    if not info["passed"]:
        raise ValueError("Conflicting observations")
    report(json.loads((here / "grid_probe.json").read_bytes())["rows"], groups)
