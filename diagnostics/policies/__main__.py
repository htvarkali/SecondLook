"""Descriptive split within wave-zero development rows only."""
import csv
import json
from pathlib import Path

from .policy import comparison, evaluate, fit

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]/"extensions/results/wave-0/development.jsonl"


def run():
    rows = [json.loads(line) for line in DEV.read_text().splitlines()]
    if len(rows) != 8*192 or any(r["split"] not in ("fit", "tune") for r in rows):
        raise ValueError("unexpected development cohort")
    summaries, comparisons = [], []
    for cell in sorted({r["cell"] for r in rows}):
        train, tune = [sorted((r for r in rows if r["cell"] == cell and r["split"] == s),
                              key=lambda r: r["index"]) for s in ("fit", "tune")]
        if (len(train), len(tune)) != (128, 64):
            raise ValueError("wrong cell size")
        policy = fit(train, tune[:32])
        summary, paired = evaluate(policy, tune[32:])
        summaries.extend(summary)
        comparisons.append({**policy.spec(), **comparison(paired, policy.cutoff)})
    for name, table in (("development", summaries), ("comparisons", comparisons)):
        with (HERE/f"{name}.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    run()
