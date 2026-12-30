"""Check the exact zero-output Hessian and contrast it with the archived XOR pilot."""
import csv
from pathlib import Path

import numpy as np

from gen import Net, SET


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/codex_xor_200_seeds.csv"
OUTPUT = ROOT / "results/plateau_check.csv"
TOL = 1e-12


def inertia(eigenvalues, tol=TOL):
    """Return (negative, numerically zero, positive) counts for each spectrum."""
    if not np.isfinite(eigenvalues).all() or tol < 0:
        raise ValueError("Expected finite eigenvalues and a nonnegative tolerance")
    negative = (eigenvalues < -tol).sum(axis=-1)
    positive = (eigenvalues > tol).sum(axis=-1)
    return np.stack([negative, eigenvalues.shape[-1] - negative - positive, positive], axis=-1)


def pilot_spectra():
    """Extract exactly one checkpoint per archived 2-2-1 start."""
    spectra = {}
    with PILOT.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["step"]) == 100:
                seed = int(row["seed"])
                if seed in spectra:
                    raise ValueError(f"Duplicate step-100 record for seed {seed}")
                spectra[seed] = [float(row[f"eig_{i}"]) for i in range(1, 10)]
    if set(spectra) != set(range(200)):
        raise ValueError("Expected step 100 for each archived seed 0 through 199")
    return np.array(list(spectra.values()))


def checks(points=500):
    rng = np.random.default_rng(77)
    rows = []
    for name, (d, m) in SET.items():
        net = Net(d, m)
        params = rng.uniform(-1, 1, (points, net.p))
        params[:, -m - 1:] = 0
        eig = np.linalg.eigvalsh(net.hess(params))
        counts = inertia(eig)
        matches = (counts == (m, m * d, m + 1)).all(axis=1)
        row = dict(
            network=name, hidden_units=m, points=points,
            points_with_exactly_m_negative=int((counts[:, 0] == m).sum()),
            expected_zero=m * d, expected_positive=m + 1,
            full_inertia_matches=int(matches.sum()), tolerance=TOL,
            pilot_step100_points="", pilot_step100_with_m_negative="",
        )
        if (d, m) == (2, 2):
            pilot = inertia(pilot_spectra())
            row["pilot_step100_points"] = len(pilot)
            row["pilot_step100_with_m_negative"] = int((pilot[:, 0] == m).sum())
        rows.append(row)
    return rows


def main():
    rows = checks()
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["network"], row["full_inertia_matches"], "of", row["points"])


if __name__ == "__main__":
    main()
