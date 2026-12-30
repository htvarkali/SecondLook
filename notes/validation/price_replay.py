"""Two-sided check-price interval on the two development datasets only."""

import json
import sys
from fractions import Fraction
from pathlib import Path

from boundary import critical, pin, totals
from certify import Problem
from runs import Support


def replay(folder):
    specs = json.loads((folder / "freeze.json").read_text())["tasks"]
    with (folder / "paths.jsonl").open() as f:
        records = [r for r in map(json.loads, f) if r["split"] == "fit"]
    for task, spec in sorted(specs.items()):
        rows = [r for r in records if r["task"] == task]
        p = Problem(
            tuple(range(0, 81, 5)), [r["hit"] for r in rows], spec["update_ns"], spec["check_ns"]
        )
        assert len(rows) == 64
        for row, h in zip(rows, p.hits):
            assert tuple(t for t, _ in row["checks"]) == p.grid
            assert next((t for t, x in row["checks"] if x >= row["target"]), None) == h
        cells = {(i, t) for i, h in enumerate(p.hits) if h is not None for t in p.grid if t > h}
        actual = {
            cell
            for cell in cells
            if rows[cell[0]]["checks"][cell[1] // 5][1] < rows[cell[0]]["target"]
        }
        result = pin(p, actual)
        assert result.price is not None
        # Independent exhaustive extremal checks for the returned signed certificate.
        for extreme in (result.misses, cells - result.hits):
            assert critical(p, extreme)[0] == result.price
        model = Support(p.grid, p.hits, result.price.denominator, result.price.numerator)
        lower = model.singleton_lower(actual)
        assert lower == len(result.misses) and model.minimum_immediate(actual) is None
        print(task, "original", Fraction(p.check, p.update), "boundary", result.price)
        print("  miss lower bound", lower, "required positive count", len(result.hits))
        print("  misses", sorted(result.misses), "hits", sorted(result.hits))
        print("  support", p.support, totals(p, p.support, actual)[:3])
        print("  rival", result.rival, totals(p, result.rival, actual)[:3])


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
