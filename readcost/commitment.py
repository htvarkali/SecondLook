"""Exact upper bound for policies that precommit just the first two prefix lengths."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from frontier import ALPHA, coefficients, masses, objective, rational, validate


def bound(size, target, grid, counts, fee, penalty, price, limit=ALPHA):
    """Allow arbitrary rejection/finish at look one and fully adaptive decisions from look two."""
    validate(size, target, grid, counts, fee, penalty)
    if not rational(price) or price < 0 or not rational(limit) or not 0 < limit < 1:
        raise ValueError("Invalid multiplier or error budget")
    scale, levels = masses(size, target, grid, counts)
    num, den = price.numerator, price.denominator
    unit = den * scale * len(counts)
    unrestricted = {}
    results = {(0, 0): 0}
    for i in range(len(grid), 0, -1):
        n = grid[i - 1]
        fail, hit, null = levels[i]
        fee_mass = [den * fee * (f + h) for f, h in zip(fail, hit, strict=True)]
        stop = [
            max(0, den * ((size - n) * f - penalty * h) + fee_mass[x] - num * len(counts) * null[x])
            for x, (f, h) in enumerate(zip(fail, hit, strict=True))
        ]
        multiplicity = coefficients(n, target - 1)

        def start(values):
            return sum(c * v for c, v in zip(multiplicity, values, strict=True)) - fee * unit

        results[n, 0] = start(stop)
        full = stop.copy()
        for m, later in unrestricted.items():
            kernels = coefficients(m - n, target - 1)
            forced = stop.copy()
            for x in range(min(len(later), len(stop))):
                jump = sum(a * b for a, b in zip(kernels, later[x:])) - fee_mass[x]
                forced[x] = max(forced[x], jump)
                full[x] = max(full[x], jump)
            results[n, m] = start(forced)
        while full and full[-1] == 0:
            full.pop()
        unrestricted[n] = full
    return {key: Fraction(value, unit) + price * limit for key, value in results.items()}


def report(base):
    output = {}
    for task, fit in json.loads((base / "cert.json").read_bytes()).items():
        args = 6000, fit["target"], fit["grid"], fit["counts"], fit["fee"], fit["penalty"]
        price = Fraction(fit["bound_price"])
        weights = masses(*args[:4])
        if not (0 <= fit["other_ticks"] <= fit["ticks"] == 2**32):
            raise ArithmeticError("Invalid probability")
        mix = Fraction(fit["other_ticks"], fit["ticks"])
        low, risk = 0, 0
        for component, prob in (("safe", 1 - mix), ("other", mix)):
            value, error = objective(*args, weights, fit[component])
            low += prob * value
            risk += prob * error
        if risk > ALPHA or risk != Fraction(fit["risk"]) or low != Fraction(fit["lower"]):
            raise ArithmeticError("Invalid feasible lower bound")
        candidates = bound(*args, price)
        upper = max(candidates.values())
        if upper > Fraction(fit["upper"]):
            raise ArithmeticError("Relaxation inconsistency")
        output[task] = dict(
            candidates=len(candidates),
            maximizing_prefixes=max(candidates, key=candidates.get),
            multiplier=price,
            committed_upper=upper,
            adaptive_lower=low,
            premium_lower=low - upper,
        )
        print(
            task,
            len(candidates),
            max(candidates, key=candidates.get),
            float(upper),
            float(low),
            float(low - upper),
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = report(Path(__file__).parent)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, default=str, sort_keys=True)
        f.write("\n")
