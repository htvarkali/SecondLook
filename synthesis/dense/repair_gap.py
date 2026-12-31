"""How much can the optimal individual quota improve worst-case item cost?"""
from fractions import Fraction
import json
from math import comb
from pathlib import Path


def worst_case(k, n, d):
    """Costs for old-first and a minimax rule with a unit price per query."""
    m = n-k
    if k < 1 or not 0 <= d <= min(k,m):
        raise ValueError("Infeasible problem")
    weights = [comb(k,a)*comb(m,a) for a in range(d+1)]
    mean = sum(Fraction(w*a*(m+1),a+1) for a,w in enumerate(weights))/sum(weights)
    return k+Fraction(d*(m+1),d+1), k+mean


if __name__ == "__main__":
    plan = json.loads(Path(__file__).with_name("development").joinpath("freeze.json").read_bytes())["plan"]
    n = 12288
    k = n-plan["target"]+1
    old, best = worst_case(k,n,128)
    print(f"Old {float(old):.9f}  Minimax {float(best):.9f}  Gap {float(old-best):.9f} items")
