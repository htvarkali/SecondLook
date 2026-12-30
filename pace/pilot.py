"""Engineering checks on the 24 historical pilot seeds. No holdout scoring."""
import json
from random import Random
from .training import PILOT, run
from impact.training import TASKS

RATES = (.0015, .003, .006, .012)
def main():
    pilot = json.loads(PILOT.read_text())
    rng = Random(35561)
    for task in TASKS:
        run(task, pilot[task]["pilots"][0]["seed"], None)
    for i in range(12):
        pairs = [(t, lr) for t in TASKS for lr in RATES]
        rng.shuffle(pairs)
        for task, rate in pairs:
            rec = pilot[task]["pilots"][i]
            row = run(task, rec["seed"], None, rate)
            if rate == .003 and [c for _, c in row["checks"]] != rec["counts"][:len(row["checks"])]:
                raise ValueError("Inconsistent baseline")
            print(json.dumps(row, allow_nan=False))
if __name__ == "__main__":
    main()
