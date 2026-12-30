"""Fit a research candidate on the published six development paths per task."""

import json
from fractions import Fraction
from pathlib import Path
import argparse
from frontier import certify


def fit_development(root):
    folder = Path(root) / "late/calibration"
    params = json.loads((folder / "policy.json").read_bytes())
    paths = [json.loads(line) for line in (folder / "paths.jsonl").read_bytes().splitlines()]
    grid = list(range(512, 6000, 512))
    report = {}
    for task, settings in params.items():
        counts = []
        target = settings["target"]
        for row in paths:
            if row["task"] == task:
                for k in row["counts"][settings["start"] // 10 - 1 :]:
                    counts.append(k)
                    if k >= target:
                        break
        if (
            sum(k < target for k in counts) != settings["below_checks"]
            or sum(k >= target for k in counts) != 6
        ):
            raise ValueError("Development check mismatch")
        certificate = certify(6000, target, grid, counts)
        gap = certificate["upper"] - certificate["lower"]
        if gap < 0 or gap > Fraction(1, 100):
            raise ArithmeticError(
                f"Gap too large to certify near optimality for {task}: {float(gap)}"
            )
        report[task] = dict(
            grid=grid, target=target, counts=counts, fee=250, penalty=6000, gap=gap, **certificate
        )
        print(
            task,
            len(counts),
            {k: float(report[task][k]) for k in ("lower", "upper", "gap", "risk", "bound_price")},
            "first",
            [
                grid[certificate[key][0][0] - 1] if certificate[key][0][0] else 0
                for key in ("safe", "other")
            ],
            flush=True,
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = fit_development(args.root)
    with args.out.open("x") as f:
        json.dump(result, f, default=str, sort_keys=True, separators=(",", ":"))
        f.write("\n")
