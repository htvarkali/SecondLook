"""Check overlap, the sign summaries, and rank of the pilot output Jacobian."""
import csv
from math import comb
from paths import RESULTS

import numpy as np

from independent import backward, X



def rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    branch = rows("endpoints_by_start.csv")
    paired = rows("both_signs.csv")
    estimates = rows("endpoints.csv")
    sets = {}
    for row in estimates:
        key = row["direction"], row["radius"]
        group = [z for z in branch if (z["direction"],z["radius"]) == key]
        assert len({z["seed"] for z in group}) == len(group) == 200
        rescued = sorted(int(z["seed"]) for z in group if float(z["reference"]) >= .01 > float(z["treated"]))
        harmed = sorted(int(z["seed"]) for z in group if float(z["treated"]) >= .01 > float(z["reference"]))
        check, = [z for z in paired if (z["direction"],z["radius"]) == key]
        assert len(rescued) == int(check["helped"]) == int(row["rescued"])
        assert len(harmed) == int(check["spoiled"]) == int(row["spoiled"])
        assert int(row["misses"]) == 33 - len(rescued) + len(harmed)
        sets[key] = set(rescued)

    w = np.stack([np.random.default_rng(i).uniform(-1, 1, 9) for i in range(200)])
    for _ in range(100):
        w -= backward(w)[1]

    def predict(weights):
        a = 1/(1+np.exp(-X @ weights[:, :3].T))
        b = 1/(1+np.exp(-X @ weights[:, 3:6].T))
        return (1/(1+np.exp(-(a*weights[:, 6]+b*weights[:, 7]+weights[:, 8])))).T

    jac = np.stack([predict(w + 1e-20j*e).imag/1e-20 for e in np.eye(9)], axis=2)
    singular = np.linalg.svd(jac, compute_uv=False)
    assert jac.shape == (200, 4, 9)
    a, b = sets["lowest", "0.1"], sets["second", "0.1"]
    selected, = [r for r in estimates if r["direction"] == "lowest" and r["radius"] == "0.1"]
    wins, losses = int(selected["rescued"]), int(selected["spoiled"])
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    p_value = min(1., 2 * tail)
    lines = [f"First-direction rescues at 0.1 = {sorted(a)}",
             f"Second-direction rescues at 0.1 = {sorted(b)}",
             f"Overlap = {len(a & b)}",
             f"Disjoint probability for independent uniform sets of sizes {len(a)} and {len(b)} among 33 = "
             f"{comb(33-len(a), len(b))/comb(33, len(b)):.6f}",
             f"Two-sided exact paired sign test for {wins} to {losses} = {p_value:.4f}, unadjusted",
             f"Step-100 prediction Jacobians of rank 4 at absolute tolerance 1e-10 = "
             f"{(singular[:, -1] > 1e-10).sum()}/200",
             f"Smallest observed fourth singular value = {min(singular[:, -1]):.9g}"]
    result = "\n".join(lines)+"\n"
    print(result, end="")
    (RESULTS / "checks.txt").write_text(result)


if __name__ == "__main__":
    main()
