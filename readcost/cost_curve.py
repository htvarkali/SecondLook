"""Profile the joint policy by full count on a fixed grid. No training records are read."""

from pathlib import Path
import json
import csv
import argparse
import numpy as np
from jump import evaluate
from frontier import caps


def profile(base, out):
    bundle = json.loads((base / "cert.json").read_bytes())
    with out.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "count",
                "target",
                "dev_occurrences",
                "failure_saved",
                "extra_reads",
                "miss_probability",
                "net",
                "break_even",
            ]
        )
        for task, fit in bundle.items():
            n = fit["grid"]
            t = fit["target"]
            coin = fit["other_ticks"] / fit["ticks"]
            cuts = caps(6000, t, n)[1:]

            def at(counts):
                total = np.zeros(3)
                for prob, idx in ((1 - coin, "safe"), (coin, "other")):
                    result = evaluate(n, cuts, fit[idx], counts, t)
                    total += prob * np.array(list(result.values()))
                return total

            sums = np.zeros(3)
            points = sorted(
                set(fit["counts"])
                | {
                    max(0, t + x)
                    for x in (-150, -100, -75, -50, -25, -15, -10, -5, -1, 0, 1, 5, 15, 50)
                }
            )
            for k in points:
                count = fit["counts"].count(k)
                values = at([k])
                sums += count * values

                def row(label, mults, v):
                    saved, reads, miss = v
                    credit = saved - fit["penalty"] * miss
                    net = credit - fit["fee"] * reads
                    threshold = credit / reads if reads > 1e-10 else ""
                    writer.writerow([task, label, t, mults, *v, net, threshold])
                    return net

                row(k, count, values)
            score = row("aggregate", len(fit["counts"]), sums)
            from fractions import Fraction

            if abs(float(Fraction(fit["lower"])) * len(fit["counts"]) - score) > 1e-6:
                raise ArithmeticError("Cost curve disagrees with exact value")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    profile(Path(__file__).parent, args.out)
