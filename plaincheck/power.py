"""Conditional rejection probabilities for the measured histories, without fitting or retraining."""

from math import comb
from pathlib import Path

import numpy as np
from census import limits
from replay_plain import TASKS, audit, load_rows, verify
from run_plain import BASE, policies
from scipy.stats import hypergeom


def guaranteed(n, t, l, g, j):
    """Exact all-order criterion, not an estimate. See THEORY.md."""
    if not 0 < t <= l // 2 or l >= n or not 0 < g <= t or not 0 <= j <= t - g:
        raise ValueError("Outside the lemma")
    m = n - t
    d = g + j
    tail = sum(comb(l - t, i) * comb(n - l, d - i) for i in range(j + 1))
    return 100 * tail <= comb(m, d)


def power(t, k, a, u):
    """Average over fresh padding and the remaining random prefix, holding the past fixed."""
    if not 0 <= u <= min(k, a) or not a < t or k - u > 6000 - a:
        raise ValueError("Inconsistent state")
    ordinary, table = limits(t)
    y = np.arange(max(0, t - a - (6000 - a - (k - u))), min(t - a, k - u) + 1)
    weight = hypergeom.pmf(y, 6000 - a, k - u, t - a)
    if not np.isclose(weight.sum(), 1):
        raise ArithmeticError("Lost probability")
    c = u + y
    conditional = hypergeom.cdf(np.asarray(table)[c], 6000 - t, k - c, 3584 - t)
    return float(hypergeom.cdf(ordinary, 6000, k, 3584)), float(weight @ conditional)


def report(folder):
    rows = load_rows(folder)
    groups, info = audit(rows, policies())
    if not info["passed"]:
        raise ValueError("Prediction mismatch")
    print("# Does the history contain useful information?\n")
    print(
        "Descriptive one-check calculations on observed histories after the first check. Only steps with full reference bits are eligible. Means integrate over a fresh order at that step. Earlier histories stay fixed. The two columns are rejection probabilities, so higher is better on failures and lower on passes. A guaranteed rejection is certified for every new order. These are neither trajectory forecasts nor timing estimates.\n"
    )
    print(
        "| Task | Full status | Checks | Mean prior IDs | Mean retained correct | Uniform % | History % | Guaranteed |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for task, t in zip(TASKS, (486, 117), strict=True):
        cells = {"fail": [], "pass": []}
        missing = 0
        for full, row in zip(groups[task]["full"], groups[task]["history"], strict=True):
            seed = row["seed"]
            reference = verify(full, task, seed, "full", None)[2]
            observed = verify(row, task, seed, "history", None)[2]
            old = None
            for step, (ids, bits) in observed.items():
                if old is not None:
                    if step not in reference:
                        missing += 1
                    else:
                        all_bits = reference[step][1]
                        k = int(all_bits.sum())
                        a = len(old)
                        u = int(all_bits[old].sum())
                        alone, hist = power(t, k, a, u)
                        cert = k < t and guaranteed(6000, t, 3584, t - k, k - u)
                        if (cert and abs(hist - 1) > 1e-9) or (
                            k >= t and max(alone, hist) > 0.010000001
                        ):
                            raise ArithmeticError("Certificate or risk mismatch")
                        cells["fail" if k < t else "pass"].append((a, u, alone, hist, cert))
                old = ids[bits != 0]
        for label, values in cells.items():
            if not values:
                continue
            a, u, alone, hist, cert = np.asarray(values).T
            print(
                f"| {task} | {label} | {len(values)} | {a.mean():.1f} | {u.mean():.1f} | {100 * alone.mean():.3f} | {100 * hist.mean():.3f} | {int(cert.sum())} |"
            )
        print(f"| {task} | unavailable | {missing} | — | — | — | — | — |")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=BASE / "results")
    report(p.parse_args().input)
