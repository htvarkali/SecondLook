"""Generate the descriptive timing frontier using only published wave-0 rows."""
import csv
from collections import defaultdict
from fractions import Fraction
import hashlib
from pathlib import Path

from . import TIMES, ceiling, delay_terms, optimum, residual

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1]/"extensions/results/wave-0/decisions.csv"
EXPECTED = "61e3741dce354d5686d2fb039dc740ff9c52982455a3b85edfb6776a68b700d1"


def old_groups():
    if hashlib.sha256(INPUT.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unverified historical data")
    data = defaultdict(list)
    with INPUT.open(newline="") as f:
        for row in csv.DictReader(f):
            if (row["method"], row["split"], row["forest_seed"]) == ("TimeCheap", "test", "0"):
                data[row["cell"]].append(row)
    if len(data) != 8 or any(len(g) != 256 or len({x["seed"] for x in g}) != 256 for g in data.values()):
        raise ValueError("Expected eight full paired cohorts")
    return data


def formatted(number):
    return "" if number is None else f"{float(number):.6f}"


def table():
    for cell, rows in sorted(old_groups().items()):
        ref = sum(Fraction(r["cost"]) for r in rows) / sum(int(r["success"]) for r in rows)
        goal = Fraction(17, 20)*ref
        hits = [int(r["hit"]) if r["hit"] else None for r in rows]
        for fee in (0, 4):
            for t in TIMES:
                best = optimum(hits, t, fee)
                f = sum(residual(y, t, fee, goal) for y in hits)
                if (f <= 0) != (best <= goal):
                    raise ArithmeticError("Residual and explicit sort disagree")
                extra, lost = (None, None) if t == TIMES[-1] else delay_terms(hits, t, t+5, fee, goal)
                if extra is not None and sum(residual(y, t+5, fee, goal) for y in hits) != f+extra-lost:
                    raise ArithmeticError("Timing decomposition failed")
                yield dict(cell=cell, t=t, fee=fee, early=sum(y is not None and y <= t for y in hits),
                           baseline=formatted(ref), optimum=formatted(best), cap=formatted(ceiling(hits,t,goal)),
                           feasible_15pct=int(best <= goal), total_residual=formatted(f),
                           delay_work=formatted(extra), delay_fee_avoided=formatted(lost))


if __name__ == "__main__":
    results = list(table())
    with (HERE/"frontier.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
