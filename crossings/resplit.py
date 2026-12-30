"""Conditional reassignment of the two existing image panels. No training."""

import argparse
from pathlib import Path
from statistics import median

from collect import encode
from event_report import CELLS, TARGETS, event_report
from priced_check import status
from repartition import draw_panels
from report import HERE, read_records
from schedule_report import _group, _timing

DRAWS = 256
SEED = 263119


def original_prices(rows):
    result = {}
    for cell, group in _group(rows).items():
        timing = _timing(group)
        result[cell] = timing["interval_median_ns"], timing["check_median_ns"]
    return result


def analyze(rows, prices, draw):
    events, _ = event_report(rows)
    counts = []
    for cell, group in _group(rows).items():
        selected = [e for e in events if (e["task"], e["model"]) == cell]
        fixed = {}
        for k in TARGETS[cell[0]]:
            fixed[str(k)] = {
                panel: status([[v >= k for v in r[panel + "_hits"]] for r in group], *prices[cell])
                for panel in ("a", "b")
            }
        counts.append(
            dict(
                task=cell[0],
                model=cell[1],
                candidates=sum(e["candidate"] for e in selected),
                confirmed=sum(e["confirmed"] for e in selected),
                fixed=fixed,
            )
        )
    return dict(draw=draw, cells=counts, criterion=sum(c["confirmed"] >= 4 for c in counts) >= 3)


def distribution(numbers):
    return f"{median(numbers):g} ({min(numbers)}–{max(numbers)})"


def markdown(batch):
    n = len(batch)
    if n != DRAWS or [d["draw"] for d in batch] != list(range(n)):
        raise ValueError("Expected the fixed sequence of draws")
    cell_rows = []
    paired = []
    for i, (task, model) in enumerate(CELLS):
        group = [draw["cells"][i] for draw in batch]
        if any((c["task"], c["model"]) != (task, model) for c in group):
            raise ValueError("Mismatched cells")
        name = f"CIFAR-{task[5:]} {model}"
        a = [c["candidates"] for c in group]
        b = [c["confirmed"] for c in group]
        cell_rows.append(
            f"| {name} | {distribution(a)} | {distribution(b)} | {sum(x >= 4 for x in b)} |"
        )
        for k in TARGETS[task]:
            pairs = [c["fixed"][str(k)] for c in group]
            numbers = [
                sum(p[panel] == label for p in pairs)
                for label in ("no_hit", "suboptimal", "outside")
                for panel in "ab"
            ]
            numbers.append(sum(p["a"] == p["b"] == "outside" for p in pairs))
            paired.append("| " + " | ".join(map(str, [name, f"{k / 10:g}%", *numbers])) + " |")
    positive = sum(draw["criterion"] for draw in batch)
    return "\n".join(
        [
            "# How much does the validation split matter?",
            "",
            "[Exploratory plan](../RESPLIT_PLAN.md) · [Draw records](draws.jsonl) · [Original report](REPORT.md) · [Price map](MAP.md)",
            "",
            f"**{positive} of {n} reassignments met the original frequency rule.** "
            "Each draw splits the same 2,000 images per task into two balanced panels. "
            "A selects a fresh pair and threshold for each start. B checks that same choice. "
            "The observed study failed its criterion. These draws leave that verdict unchanged.",
            "",
            "Counts out of 16 starts are medians with the full observed range in parentheses. "
            "The last column counts draws out of 256. The joint rule requires three cells with at least four confirmations.",
            "",
            "| Cell | A candidates | B confirmations | Draws with ≥4 confirmations |",
            "|---|---:|---:|---:|",
            *cell_rows,
            "",
            "## Fixed targets at the measured prices",
            "",
            "Each count is out of 256. No hit means no start reached the target. Loses means a rival beat support "
            "on complete histories. Outside means support won or tied, yet misses only at the next support "
            "points could not establish that result. Both means outside on A and B in the same draw. "
            "The categories where first hits or next-support misses suffice are retained in the draw records.",
            "",
            "| Cell | Target | No hit A | No hit B | Loses A | Loses B | Outside A | Outside B | Both |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *paired,
            "",
            "All reassigned panels share the same image pools and trained weights. "
            "These simulated draws describe sensitivity to assigning images within the pool. "
            "They do not increase the number of training starts. No new live timing or external replication was performed.",
            "",
        ]
    )


def render(source, dest):
    rows, _, _ = read_records(source)
    prices = original_prices(rows)
    batch = [
        analyze(sample, prices, j)
        for j, sample in enumerate(draw_panels(rows, draws=DRAWS, seed=SEED))
    ]
    text = markdown(batch)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "draws.jsonl").write_text("".join(encode(x) + "\n" for x in batch))
    (dest / "RESPLIT.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    render(HERE / "results", opt.out)
