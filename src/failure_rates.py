"""Regenerate the four Task 1 pilot screens from the repository root."""

import argparse
import csv
from pathlib import Path

import numpy as np

from gen import SET, Net, run

NETWORKS = ("xor_2-3-1", "xor_2-4-1", "par3_3-3-1", "par3_3-4-1")
SEED = 1001
RUNS = 200
STEPS = 20_000
RATE = 1.0
RADIUS = 1.0
CUTOFF = 0.01


def classify(earlier, final):
    """Count final failures and flag the ones still improving near the budget."""
    if not (np.isfinite(earlier).all() and np.isfinite(final).all()):
        raise ValueError("Nonfinite loss in pilot")
    failed = final >= CUTOFF
    improving = failed & (final < 0.99 * earlier)
    return failed, improving


def screen(name):
    net = Net(*SET[name])
    errors = net.check()
    if not np.isfinite(errors).all() or max(errors) >= 1e-8:
        raise ArithmeticError(f"Derivative check failed for {name}: {errors}")

    # Preserve the supplied generator's batched RNG convention.
    trial = run(net, SEED, RUNS, lr=RATE, R=RADIUS, T=STEPS, record=False)
    earlier, final = trial["F90"], trial["F"]
    failed, improving = classify(earlier, final)
    count = int(failed.sum())
    summary = dict(
        network=name, parameters=net.p, batch_seed=SEED, runs=RUNS,
        learning_rate=RATE, init_radius=RADIUS, steps=STEPS, cutoff=CUTOFF,
        failures=count, failure_rate=count / RUNS,
        improving_failures=int(improving.sum()),
        grad_max_abs_error=errors[0], hess_max_abs_error=errors[1],
    )
    print(f"{name}: {count}/{RUNS} failed ({count/RUNS:.1%}), "
          f"{improving.sum()} failures still improving", flush=True)
    rows = [
        dict(network=name, batch_seed=SEED, run_index=i, loss_18000=earlier[i],
             loss_20000=final[i], failed=int(failed[i]),
             improving_failure=int(improving[i]))
        for i in range(RUNS)
    ]
    return summary, rows


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    summaries, trials = [], []
    for name in NETWORKS:
        summary, rows = screen(name)
        summaries.append(summary)
        trials.extend(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "task1_failure_rates.csv", summaries)
    write_table(args.output_dir / "task1_runs.csv", trials)


if __name__ == "__main__":
    main()
