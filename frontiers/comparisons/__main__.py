"""Reproduce only the pre-existing development split of the eight settings."""
import csv
import json
from pathlib import Path

from .benchmark import evaluate, fit

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]/"extensions/results/wave-0/development.jsonl"


def main():
    data = [json.loads(line) for line in DEV.read_text().splitlines()]
    if len(data) != 8*192 or any(r["split"] not in ("fit", "tune") for r in data):
        raise ValueError("unexpected development cohort")
    summaries, terms = [], []
    for cell in sorted({r["cell"] for r in data}):
        train, tune = [sorted((r for r in data if r["cell"] == cell and r["split"] == split),
                              key=lambda r: r["index"]) for split in ("fit", "tune")]
        for subset, size in ((train, 128), (tune, 64)):
            if [r["index"] for r in subset] != list(range(size)):
                raise ValueError("missing or repeated development rows")
        model = fit(train, tune[:32])
        table, parts = evaluate(model, tune[32:])
        summaries.extend(table)
        terms.extend(parts)
    for name, rows in (("development", summaries), ("routing", terms)):
        with (HERE/f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
