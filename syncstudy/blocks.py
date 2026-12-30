"""Descriptive drift check for the synchronization study, after the original decision."""

import json
from pathlib import Path
import argparse
from statistics import mean


def analyze(rows):
    text = [
        "# Sensitivity to the six balanced time blocks",
        "",
        "This analysis was added after the experiment began. It does not change the [primary decision](results/REPORT.md). Each block covers six consecutive starts per task, with each arm in each position once. The clock includes failures. The optimized control averages the two full-check arms on each start.",
        "",
        "| Task | Block | Control ms per attempt | Screen ms per attempt | Savings per hit in block | Savings per hit excluding block |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in ("noisy100", "tiny200"):
        table = {}
        for r in rows:
            if r["task"] == task:
                table.setdefault(r["seed"], {})[r["arm"]] = r
        if len(table) != 36 or any(len(z) != 6 for z in table.values()):
            raise ValueError("Incomplete study")
        groups = [table[k] for k in sorted(table)]

        def contrast(group):
            def avg(arms, key):
                return mean(z[a][key] for z in group for a in arms)

            reference = ("fast", "twin")
            candidate = ("pair",)
            x = avg(reference, "wall_ns") / 1e6
            y = avg(candidate, "wall_ns") / 1e6
            u = avg(reference, "solved")
            v = avg(candidate, "solved")
            gain = f"{100 * (1 - y * u / (x * v)):+.2f}%" if min(u, v) > 0 else "undefined"
            return x, y, gain

        for i in range(0, 36, 6):
            x, y, small = contrast(groups[i : i + 6])
            large = contrast(groups[:i] + groups[i + 6 :])[2]
            text.append(f"| {task} | {i // 6 + 1} | {x:.2f} | {y:.2f} | {small} | {large} |")
    text.extend(
        [
            "",
            "These blocks confound seed mix with device state. The overlapping leave-one-block estimates diagnose sensitivity to a short period. They are not independent replications or confidence bounds.",
            "",
        ]
    )
    return "\n".join(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(__file__).parent / "results/attempts.jsonl")
    args = p.parse_args()
    print(analyze([json.loads(row) for row in args.input.read_bytes().splitlines()]), end="")
