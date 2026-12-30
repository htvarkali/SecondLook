"""Integration checks on spent calibration data and disposable GPU seeds only."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import decisions
from fallback import summarize_fallback
from training import CELLS, T, D, H, CUTS, tensors, seed_of, attempt

PILOT = Path(__file__).resolve().parent / "pilot"


def main():
    torch.set_num_threads(1)
    targets = json.loads((PILOT/"targets.json").read_text())
    records = [json.loads(s) for s in (PILOT/"calibration.jsonl").read_text().splitlines()]
    rows = []
    for i, cell in enumerate(CELLS):
        trials = [r for r in records if r["cell"] == cell]
        target = targets[cell]
        hit = np.array([next((j*5 for j, a in enumerate(r["accuracy"]) if a >= target), D+1)
                        for r in trials])
        a = np.array([r["cheap"] for r in trials])
        b = np.column_stack([a, np.array([r["extra"] for r in trials])])
        data = (hit, a, b)
        policy = decisions.fit(tuple(x[:7] for x in data), tuple(x[7:] for x in data),
                               t=T, deadline=D, h=H, cutoffs=CUTS, trees=32)
        results = policy.evaluate(data)
        fixed, rich = results["Fixed"], results["TimeRich"]
        mix = summarize_fallback(fixed["cost"], fixed["success"], rich["cost"], rich["success"],
                                 T, policy.choices["Fixed"].cutoff,
                                 policy.choices["TimeRich"].cutoff, H, 710+i)
        inputs = tensors(cell.split("_")[0], "mps")
        for method in ("Fixed", "TimeCheap", "TimeRich"):
            # These disposable timings include cold starts. No speed comparisons.
            r = attempt(cell, seed_of(cell, "smoke", 0), inputs, target, method=method, policy=policy)
            rows.append(dict(cell=cell, method=method, seed=r["seed"], device=r["device"],
                             parameters=r["parameters"], target=target, hit=r["hit"], stop=r["stop"],
                             warning=r["warning"], seconds=r["seconds"], pilot_solves=int((hit<=D).sum()),
                             pilot_mix_ratio=mix["mix_vs_timeout_ratio"], pilot_mc_ratio=mix["mc_ratio"]))
        print(cell, [round(r["seconds"], 4) for r in rows[-3:]], flush=True)
    with (PILOT / "integration.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
