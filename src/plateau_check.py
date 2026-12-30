"""Numerical check of the plateau proposition in notes/theory-plateau.md."""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from gen import Net, SET
rng = np.random.default_rng(77); rows = []
for name, (d, m) in SET.items():
    net = Net(d, m); P = rng.uniform(-1, 1, (500, net.p)); P[:, -m-1:] = 0
    n = (np.linalg.eigvalsh(net.hess(P)) < -1e-12).sum(1)
    rows.append(dict(network=name, hidden_units=m, points=500, points_with_exactly_m_negative=int((n == m).sum()))); print(rows[-1])
with open(Path(__file__).resolve().parents[1]/"results/plateau_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
