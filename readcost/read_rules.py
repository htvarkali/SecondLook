"""Build the fixed, envelope-adaptive and joint decision tables from development only."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import jump
import subsets
from optimizer import risk
from development import fit_development


def build(root):
    joint = fit_development(root)
    frozen = json.loads((root / "late/diagnostic.json").read_bytes())
    out = {}
    for task, fit in joint.items():
        rule = frozen[task]["rule"]
        grid, target, counts = fit["grid"], fit["target"], fit["counts"]
        if grid != rule["grid"] or rule["ticks"] != 2**32:
            raise ValueError("Wrong menu or randomization")
        fixed = {"other_ticks": rule["other_ticks"]}
        adaptive = dict(fixed)
        joint_table = {k: fit[k] for k in ("other_ticks", "safe", "other")}
        p = Fraction(rule["other_ticks"], rule["ticks"])
        bound = Fraction()
        for name, prob in [("safe", 1 - p), ("other", p)]:
            cuts = rule[name]
            bound += prob * risk(6000, target, grid, cuts)
            table = subsets.scores(grid, cuts, counts, target)
            mask = int(np.argmax(table @ np.array([1.0, -250.0, -6000.0])))
            fixed[name] = subsets.schedule(grid, cuts, target, mask)
            adaptive[name] = jump.fit(grid, cuts, counts, target, 250, 6000)
        if not 0 <= p <= 1 or bound > Fraction(1, 100) or fit["risk"] > Fraction(1, 100):
            raise ArithmeticError("Risk check failed")
        out[task] = dict(fixed=fixed, adaptive=adaptive, joint=joint_table)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = build(args.root)
    with args.out.open("x") as f:
        json.dump(data, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
