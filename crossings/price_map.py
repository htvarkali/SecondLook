"""Exploratory sensitivity of schedule verification to validation target and price."""

import argparse
from fractions import Fraction
from itertools import pairwise

import numpy as np
from collect import encode
from report import HERE, read_records
from schedule_report import _group, _timing
from schedules import H, _boundary, _mask, _totals

LABELS = ("no_hit", "suboptimal", "first_only", "immediate", "outside")


def limits(bits):
    """Bound the three nested sets of prices. None as an endpoint means infinity."""
    b = np.asarray(bits)
    if b.ndim != 2 or b.shape[0] == 0 or b.shape[1] != H + 1 or b.dtype != bool:
        raise ValueError("Expected a nonempty Boolean trajectory matrix")
    if not b.any():
        return None
    hits = [int(row.argmax()) if row.any() else None for row in b]
    support = sorted({0, H, *[h for h in hits if h is not None]})
    reference = _mask(support)
    succ = dict(pairwise(support))
    first = np.logical_or.accumulate(b, axis=1)
    immediate = first.copy()
    for i, h in enumerate(hits):
        if h not in (None, 0, H):
            immediate[i, succ[h]] = b[i, succ[h]]
    result = {"detections": sum(h is not None for h in hits), "support": support}
    for key, table in (("first", first), ("next", immediate), ("full", b)):
        price, mask = _boundary(_totals(table), reference, len(hits))
        result[key] = price
        result[key + "_rival"] = mask
    if not endpoint(result, "first") <= endpoint(result, "next") <= endpoint(result, "full"):
        raise ArithmeticError("Nested evidence gave nonnested limits")
    return result


def endpoint(result, key):
    return Fraction(*result[key]) if result[key] is not None else float("inf")


def status(result, r):
    if result is None:
        return "no_hit"
    if r > endpoint(result, "full"):
        return "suboptimal"
    if r <= endpoint(result, "first"):
        return "first_only"
    if r <= endpoint(result, "next"):
        return "immediate"
    return "outside"


def common(left, right):
    """A common price at which both panels require a disclosure outside the next support."""
    if left is None or right is None:
        return False
    return max(endpoint(x, "next") for x in (left, right)) < min(
        endpoint(x, "full") for x in (left, right)
    )


def sweep(cell, group):
    clock = _timing(group)
    r = Fraction(clock["check_median_ns"], clock["interval_median_ns"])
    data = {p: np.array([row[p + "_hits"] for row in group], dtype=int) for p in ("a", "b")}
    ends = sorted({0, 1000, *map(int, data["a"].flat), *map(int, data["b"].flat)})
    if ends[0] < 0 or ends[-1] > 1000:
        raise ValueError("Counts outside the panel")
    for lo, hi in pairwise(ends):
        a, b = (limits(data[p] >= hi) for p in ("a", "b"))
        yield dict(
            task=cell[0],
            model=cell[1],
            start=lo + 1,
            end=hi,
            measured_ratio=[r.numerator, r.denominator],
            a=a,
            b=b,
            a_status=status(a, r),
            b_status=status(b, r),
            common=common(a, b),
        )


def ranges(records, match):
    result = []
    for rec in records:
        if not match(rec):
            continue
        if result and result[-1][1] + 1 == rec["start"]:
            result[-1][1] = rec["end"]
        else:
            result.append([rec["start"], rec["end"]])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in result) or "—"


def tables(rows):
    records = []
    panel_lines = []
    paired_lines = []
    for cell, group in _group(rows).items():
        batch = list(sweep(cell, group))
        records += batch
        name = f"CIFAR-{cell[0][5:]} {cell[1]}"
        for p in ("a", "b"):
            counts = [
                sum(x["end"] - x["start"] + 1 for x in batch if x[p + "_status"] == label)
                for label in LABELS
            ]
            if sum(counts) != 1000:
                raise ValueError("Incomplete grid")
            targets = ranges(batch, lambda x: x[p + "_status"] == "outside")
            panel_lines.append(
                "| " + " | ".join(map(str, [name, p.upper(), *counts, targets])) + " |"
            )
        both = ranges(batch, lambda x: x["a_status"] == x["b_status"] == "outside")
        any_price = ranges(batch, lambda x: x["common"])
        paired_lines.append(f"| {name} | {both} | {any_price} |")
    return records, "\n".join(panel_lines), "\n".join(paired_lines)


def render_map(source, dest):
    rows, _, complete = read_records(source)
    # The accompanying interpretation concerns the released run only.
    if (
        complete["paths_sha256"]
        != "517183c5e97bb035f675f031a20eb2ddb56cc84ee46e1c810f7ac996016a363d"
    ):
        raise ValueError("For a new cohort, call tables(rows) without the original narrative")
    records, panels, paired = tables(rows)
    template = (HERE / "MAP.md.in").read_text()
    if template.count("{{PANELS}}") != 1 or template.count("{{PAIRED}}") != 1:
        raise ValueError("Unexpected report template")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "MAP.md").write_text(
        template.replace("{{PANELS}}", panels).replace("{{PAIRED}}", paired)
    )
    (dest / "regions.jsonl").write_text("".join(encode(x) + "\n" for x in records))


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render_map(args.input, args.out)
