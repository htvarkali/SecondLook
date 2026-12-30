"""Development only: failure counts by starting range, used to choose Task 2 settings. Batch seed 2002 is spent."""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from gen import Net, SET, run
STEPS = 20000; rows = []
for name, dims in SET.items():
    for R in (2, 4, 8):
        r = run(Net(*dims), 2002, 200, 1., float(R), T=STEPS, record=False); bad = r["F"] >= .01
        rows.append(dict(network=name, init_radius=R, runs=200, step_limit=STEPS, failures=int(bad.sum()), still_falling=int((bad & (r["F"] < .99*r["F90"])).sum()))); print(rows[-1], flush=True)
with open(Path(__file__).resolve().parents[1]/"results/settings_screen.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
