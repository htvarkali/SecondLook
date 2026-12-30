"""Replay on fitting records only. Invoke with the path to pace/results."""

import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path

from certify import Problem, discover, minimum
from prefix import acquire, greedy, offline
from runs import Support, certificate_bounds


def group_scan(p, callback):
    """Immediate misses in input order, stopping as soon as each count is met."""
    model = Support(p.grid, p.hits, p.update, p.check)
    candidates = {
        (i, t)
        for i, h in enumerate(p.hits)
        if h is not None
        for t in [model.succ.get(h)]
        if t is not None
    }
    required = model.minimum_immediate(candidates)
    if required is None:
        return None
    need = Counter(t for _, t in required)
    visits = []
    for i, t in sorted(candidates):
        if need[t]:
            visits.append((i, t))
            if callback(i, t):
                need[t] -= 1
    return tuple(visits) if not any(need.values()) else None


def sensitivity(p, actual, groups):
    """Exhaust distinct within-group permutations of post-hit outcomes."""
    indices = [[i for i, h in enumerate(p.hits) if h == t] for t in groups]
    patterns = [frozenset(t for j, t in actual if j == i) for i in range(len(p.hits))]
    variants = [
        sorted(
            set(permutations([patterns[i] for i in rows])),
            key=lambda ps: tuple(tuple(sorted(x)) for x in ps),
        )
        for rows in indices
    ]
    c = p.charge(0, 5)
    # Along one branch every choice compares integer intervals plus at most one
    # new setup. All changes therefore occur at integer multiples of c.
    assert c % 2 == 0
    prices = [0] + [k * c // 2 for k in range(1, 2 * len(p.grid))] + [10 * p.update]
    totals = {}
    for setup in prices:
        counts, by_cost = Counter(), Counter()
        scan_sum = greedy_sum = scans = steps = resumed = 0
        for config in product(*variants):
            outcomes = patterns.copy()
            for rows, new in zip(indices, config):
                for i, changed in zip(rows, new):
                    outcomes[i] = changed

            def callback(i, t, outcomes=outcomes):
                return t in outcomes[i]

            scan = group_scan(p, callback)
            assert scan is not None and all(t == p.hits[i] + 5 for i, t in scan)
            scan_misses = {c for c in scan if callback(*c)}
            assert p.separate(scan_misses).gap == 0
            if setup in (0, 10 * p.update):
                paid = acquire(p, callback, setup)
                assert paid.certified
            scan_cost = len(scan) * (setup + p.charge(0, 5))
            if setup in (0, 10 * p.update):
                counts[
                    "tie"
                    if paid.cost == scan_cost
                    else "prefix cheaper"
                    if paid.cost < scan_cost
                    else "scan cheaper"
                ] += 1
            alternative, used = greedy(p, callback, setup)
            resumed += len(used)
            steps += sum((t - p.hits[i]) // 5 for i, t in used)
            scans += len(scan)
            by_cost[
                "tie"
                if alternative == scan_cost
                else "greedy cheaper"
                if alternative < scan_cost
                else "scan cheaper"
            ] += 1
            scan_sum += scan_cost
            greedy_sum += alternative
        assert (steps * c + resumed * setup, scans * (c + setup)) == (greedy_sum, scan_sum)
        totals.setdefault((scans, steps, resumed), []).append(Fraction(setup, c))
        if setup in (0, 10 * p.update):
            print(
                "  order sensitivity, setup",
                setup,
                "dual",
                dict(counts),
                "greedy",
                dict(by_cost),
                "total prices (scan,greedy)",
                (scan_sum, greedy_sum),
            )
    assert len(totals) == 1, "Recompute the price regions for these different inputs"
    for (scans, steps, resumed), regions in totals.items():
        print(
            "  scan count, greedy intervals and resumed rows",
            (scans, steps, resumed),
            "range sampled",
            min(regions),
            max(regions),
            len(regions),
            "price equality b/c",
            Fraction(steps - scans, scans - resumed) if scans != resumed else "parallel",
        )


def replay(folder):
    specs = json.loads((folder / "freeze.json").read_text())["tasks"]
    with (folder / "paths.jsonl").open() as f:
        fit = [row for row in map(json.loads, f) if row["split"] == "fit"]
    for name, spec in sorted(specs.items()):
        rows = [r for r in fit if r["task"] == name]
        grid = tuple(range(0, 81, 5))
        assert len(rows) == 64
        for r in rows:
            assert tuple(t for t, _ in r["checks"]) == grid
            assert next((t for t, v in r["checks"] if v >= r["target"]), None) == r["hit"]
        p = Problem(grid, [r["hit"] for r in rows], spec["update_ns"], spec["check_ns"])
        cells = [(i, t) for i, h in enumerate(p.hits) if h is not None for t in grid if t > h]

        def missed(i, t, rows=rows, grid=grid):
            return rows[i]["checks"][grid.index(t)][1] < rows[i]["target"]

        found, batches, end = discover(p, missed)
        actual = {c for c in cells if missed(*c)}
        opt, clauses, proof = minimum(p, actual)
        assert opt is not None and found is not None and opt <= actual and found <= actual
        assert proof.gap == end.gap == 0 and len(batches) <= len(opt)
        assert len(set().union(*batches)) == sum(map(len, batches))
        print(name, "cells", len(cells), "misses", len(actual), "minimum", sorted(opt))
        print("  cuts", len(clauses), "final proof states", proof.states, "edges", proof.edges)
        print(
            "  online batches",
            list(map(len, batches)),
            "queries",
            sum(map(len, batches)),
            "misses found",
            len(found),
        )
        lower, upper = certificate_bounds(p.grid, p.hits, p.update, p.check, actual)
        assert lower == len(opt) == len(upper) and p.separate(upper).gap == 0
        model = Support(p.grid, p.hits, p.update, p.check)
        print(
            "  immediate",
            sorted(upper),
            "lower",
            lower,
            "tests",
            len(list(model.tests())),
            "critical",
            len(list(model.critical_tests())),
        )
        scan = group_scan(p, missed)
        print("  group scan", scan, "eligible for storage", len({i for i, _ in cells}))
        groups = sorted({p.hits[i] for i, _ in upper})
        assert all(t == p.hits[i] + 5 for i, t in upper)
        assert scan and p.separate(actual.intersection(scan)).gap == 0
        full = (
            sum((grid[-1] - h) * p.update for h in p.hits if h is not None) + len(cells) * p.check
        )
        print("  all post-hit work", full, "first-hit work", full_dense(p) - full)
        for setup in (0, 10 * p.update):
            outcome = acquire(p, missed, setup)
            value, witness = offline(p, actual, setup)
            assert outcome.certified and outcome.dual <= value <= outcome.cost
            assert value == len(opt) * p.charge(0, 5) + len(groups) * setup
            print(
                "  setup",
                setup,
                "offline",
                value,
                witness,
                "online",
                outcome,
                "greedy",
                greedy(p, missed, setup),
            )
        sensitivity(p, actual, groups)


def full_dense(p):
    return len(p.hits) * (p.grid[-1] * p.update + len(p.grid) * p.check)


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
