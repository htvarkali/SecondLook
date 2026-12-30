"""Attribute frozen Curvature break-even prices to disjoint continuation groups.

Descriptive accounting only. Read existing replay files and check their totals.
All contributions use the same denominator, the number of survivors at step 100.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results" / "study"
SPEC = json.loads((ROOT / "configs" / "study.json").read_text())
STEP = SPEC["warning_step"]
GROUPS = ("curvature_only", "reference_only", "both", "neither")


def rows(filename):
    with (STUDY / filename).open(newline="") as stream:
        yield from csv.DictReader(stream)


def check(value, reported, label):
    if value is None and reported == "":
        return
    if value is None or not reported or not math.isclose(
            value, float(reported), rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError(f"{label}: {value} differs from reported {reported!r}")


def continues(row, method, rule):
    if method == "Timeout":
        return True
    score = float(row[method])
    if not 0 <= score <= 1:
        raise ValueError(f"Invalid survivor score for {method}")
    return score < rule["threshold"]


def decompose(starts, rules, summary, reference):
    ref, cur = rules[reference], rules["Curvature"]
    cut_a, cut_b = ref["cutoff"], cur["cutoff"]
    if min(cut_a, cut_b) <= STEP:
        raise ValueError("Comparison requires both cutoffs after the checkpoint")
    counts = dict.fromkeys(GROUPS, 0)
    delta_hits = dict.fromkeys(GROUPS, 0)
    delta_work = dict.fromkeys(GROUPS, 0)
    work_a = work_b = hits_a = hits_b = 0
    for row in starts:
        hit = int(row["hit"]) if row["hit"] else math.inf
        work_a += min(hit, STEP)
        work_b += min(hit, STEP)
        if hit <= STEP:
            hits_a += 1
            hits_b += 1
            continue
        a = continues(row, reference, ref)
        b = continues(row, "Curvature", cur)
        group = ("both" if a else "curvature_only") if b else ("reference_only" if a else "neither")
        sa, sb = int(a and hit <= cut_a), int(b and hit <= cut_b)
        ka = min(hit, cut_a) - STEP if a else 0
        kb = min(hit, cut_b) - STEP if b else 0
        hits_a += sa
        hits_b += sb
        work_a += ka
        work_b += kb
        counts[group] += 1
        delta_hits[group] += sb - sa
        delta_work[group] += kb - ka

    m = sum(counts.values())
    a_row, b_row = summary[reference], summary["Curvature"]
    for record, solves, work, label in ((a_row, hits_a, work_a, "cost"),
                                       (b_row, hits_b, work_b, "free_cost")):
        check(len(starts), record["n"], "attempts")
        check(solves, record["solves"], "successes")
        check(work / solves if solves else None, record[label], label)
    check(m / len(starts), b_row["measured_rate"], "measurement rate")
    check(counts["neither"] + counts["reference_only"], b_row["warnings"], "Curvature warnings")
    check(counts["neither"] + counts["curvature_only"], a_row["warnings"], "reference warnings")

    # Scale each numerator by the reference success count to keep the identity exact.
    parts = {g: work_a * delta_hits[g] - hits_a * delta_work[g] for g in GROUPS}
    if sum(parts.values()) != work_a * hits_b - hits_a * work_b:
        raise ArithmeticError("Price decomposition failed")
    denominator = hits_a * m if hits_b else 0
    price = sum(parts.values()) / denominator if denominator else None
    check(price, b_row["break_even_" + reference.lower()], "break-even price")
    return dict(setting=b_row["setting"], split=b_row["split"], reference=reference,
                reference_cutoff=cut_a, curvature_cutoff=cut_b, survivors=m,
                **{g + "_n": counts[g] for g in GROUPS},
                **{g + "_contribution": parts[g] / denominator if denominator else None
                   for g in GROUPS if g != "neither"}, break_even=price)


def main():
    policies = json.loads((STUDY / "policy.json").read_text())
    starts, summary = defaultdict(list), defaultdict(dict)
    for row in rows("evaluation.csv"):
        starts[row["split"], row["setting"]].append(row)
    for row in rows("summary.csv"):
        cell = summary[row["split"], row["setting"]]
        if row["method"] in cell:
            raise ValueError("Duplicate summary row")
        cell[row["method"]] = row
    result = []
    for split, n in (("1", SPEC["evaluation"]), ("2", SPEC["low_radius_evaluation"])):
        for i, (setting, _, _) in enumerate(SPEC["settings"]):
            if split == "2" and i == 0:
                continue
            cell = starts[split, setting]
            if sorted(int(row["index"]) for row in cell) != list(range(n)):
                raise ValueError(f"Unexpected start indices for {setting}, split {split}")
            for reference in ("Timeout", "Matched"):
                result.append(decompose(cell, policies[setting], summary[split, setting], reference))
    with (STUDY / "decomposition.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
