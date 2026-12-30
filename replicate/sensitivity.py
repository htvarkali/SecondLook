"""Print exploratory receipt diagnostics. Run after the study's frozen replay."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PANEL, STARTS, BLOCK = 6000, 36, 6
TASKS = {"noisy100": (140, 486), "tiny200": (100, 117)}
DESIGNS = {
    "residual": (
        731000,
        ("full", "fixed", "adaptive", "joint", "pair", "flexible"),
        (
            ("joint", "full"),
            ("joint", "fixed"),
            ("joint", "pair"),
            ("joint", "flexible"),
            ("adaptive", "flexible"),
        ),
    ),
    "plain": (
        841000,
        ("full", "packed", "fixed", "flat", "fresh", "history"),
        (
            ("packed", "full"),
            ("history", "packed"),
            ("history", "full"),
            ("history", "fresh"),
            ("fixed", "packed"),
            ("flat", "full"),
            ("packed", "flat"),
        ),
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_bits(bits, size, count):
    require(type(count) is int and len(bits) * 4 == size, "Invalid count or packed length")
    raw = bytes.fromhex(bits)
    require(
        len(raw) * 8 == size and int.from_bytes(raw, "big").bit_count() == count,
        "Correct count differs from packed bits",
    )


def load(folder):
    meta = json.loads((folder / "session.json").read_bytes())
    raw = (folder / "attempts.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == meta["sha256"], "Receipt digest mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == meta["count"] == 432, "Expected 432 attempts")
    model = rows[0]["model"]
    base, arms, contrasts = DESIGNS[model]
    groups = {
        task: {base + d * 1000 + i: {} for i in range(STARTS)} for d, task in enumerate(TASKS)
    }
    for row in rows:
        group = groups[row["task"]][row["seed"]]
        arm = row["arm"]
        require(row["model"] == model and arm in arms and arm not in group, "Invalid roster")
        group[arm] = row
    require(
        all(len(g) == len(arms) for t in groups.values() for g in t.values()),
        "Incomplete seed",
    )
    return model, digest, arms, contrasts, groups


def inspect_seed(group, start, target, totals):
    # Each prefix constrains the same latent total, even when orders differ.
    # Intersect the bounds without adding counts or joining positions across prefixes.
    bounds = defaultdict(lambda: (0, PANEL))
    rejected = []
    terminals = {}

    def observe(step, size, count, bits):
        verify_bits(bits, size, count)
        lo, hi = bounds[step]
        lo, hi = max(lo, count), min(hi, count + PANEL - size)
        require(lo <= hi, f"Inconsistent counts at update {step}")
        bounds[step] = lo, hi

    for arm, row in group.items():
        checks, stop, solved = row["checks"], row["stop"], row["solved"]
        for field in ("wall_ns", "audit_ns", "seed", "stop", "images"):
            require(type(row[field]) is int and row[field] > 0, f"Invalid {field}")
        require(type(solved) is bool and (solved or stop == 240), "Invalid outcome")
        require(
            stop in range(start, 241, 10) and len(checks) == (stop - start) // 10 + 1,
            "Invalid schedule",
        )
        require(row["images"] == sum(c["images"] for c in checks), "Image total mismatch")
        for step, check in zip(range(start, stop + 1, 10), checks, strict=True):
            n, count = check["images"], check["count"]
            require(check["step"] == step and type(n) is int and 0 < n <= PANEL, "Bad check")
            require(n == PANEL or arm not in ("full", "packed", "flat"), "Truncated full control")
            observe(step, n, count, check["bits"])
            require(
                (n == PANEL and count >= target) == (solved and step == stop),
                "Recorded outcome differs from verified hits",
            )
            if n < PANEL:
                rejected.append((arm, step))
        observe(stop, PANEL, row["final_correct"], row["final_bits"])
        terminal = (row["final_bits"], row["weights"], row["secondary"])
        require(terminal == terminals.setdefault(stop, terminal), "Different equal-stop audits")

    full = group["full"]
    first = full["stop"] if full["solved"] else None
    for arm, step in rejected:
        tally = totals[arm]
        tally["rejected"] += 1
        lo, hi = bounds[step]
        if lo >= target:
            require(first is not None and step >= first, "Pass inconsistent with full control")
            tally["first" if step == first else "later"] += 1
            tally["terminal"] += step == group[arm]["stop"]
        elif hi >= target:
            tally["unknown"] += 1


def cost(groups, arm):
    rows = [g[arm] for g in groups]
    return sum(r["wall_ns"] for r in rows), sum(r["solved"] for r in rows)


def saving(groups, candidate, reference):
    wc, hc = cost(groups, candidate)
    wr, hr = cost(groups, reference)
    if not hc or not hr:
        return "undefined"
    return f"{100 * (wr * hc - wc * hr) / (wr * hc):.3f}"


def report(folder):
    model, digest, arms, contrasts, tasks = load(folder)
    lines = [
        f"# Exploratory sensitivity for the {model} cohort",
        "",
        f"Verified 432 receipts against session SHA-256 `{digest}`.",
        "Use alongside the frozen replay. These diagnostics do not change either study’s criteria.",
        "",
        (
            "First and Later count rejected passing checks at and after full’s first hit, respectively. "
            "Terminal misses overlap those columns. Unknown counts unresolved rejections. "
            "Complete checks and terminal audits fix the total under order invariance. "
            "For prefixes alone we intersect each count’s possible range without assuming shared order. "
            "Later checks depend on earlier decisions. Unvisited checks are excluded. "
            "These counts cannot establish a 1% risk limit."
        ),
        "",
        (
            "Savings use total wall time divided by verified hits, charging every failure. "
            "Positive percentages favor the first arm. Each omission drops the same six consecutive "
            "seeds from both arms in ascending seed order. The six estimates overlap."
        ),
    ]
    for task, records in tasks.items():
        groups = list(records.values())
        totals = {arm: Counter() for arm in arms}
        for seed, group in records.items():
            try:
                inspect_seed(group, *TASKS[task], totals)
            except ValueError as error:
                raise ValueError(f"{task} seed {seed} — {error}") from error
        lines.extend(
            [
                "",
                f"## {task} · seeds {min(records)}–{max(records)}",
                "",
                f"Full had {cost(groups, 'full')[1]} first hits available to each screen.",
                "",
                "| Arm | Hits / 36 | ms per hit | Rejections | First | Later | Terminal | Unknown |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, t in totals.items():
            wall, hits = cost(groups, arm)
            ms = f"{wall / (hits * 1e6):.3f}" if hits else "undefined"
            lines.append(
                f"| {arm} | {hits} | {ms} | {t['rejected']} | {t['first']} | {t['later']} "
                f"| {t['terminal']} | {t['unknown']} |"
            )
        lines.extend(
            [
                "",
                "| Savings (%) | All | Omit 1 | Omit 2 | Omit 3 | Omit 4 | Omit 5 | Omit 6 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        subsets = [groups] + [groups[:i] + groups[i + BLOCK :] for i in range(0, STARTS, BLOCK)]
        for a, b in contrasts:
            values = " | ".join(saving(subset, a, b) for subset in subsets)
            lines.append(f"| {a} vs {b} | {values} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="replicate/results or plaincheck/results")
    try:
        print(report(parser.parse_args().folder))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
