"""Fit the frozen late-start schedule and one-look rule using development counts only."""

from collections import Counter
from numbers import Integral

from scipy.stats import hypergeom
from screen import boundaries

FLOORS = {"noisy100": 120, "tiny200": 60}
PANEL = 6_000
PREFIXES = tuple(range(512, 4097, 512))
SCALE = 10**12


def fit(task, paths):
    """Return JSON-safe decisions. All times are update counts and scores are in trillionths of an image."""
    if task not in FLOORS:
        raise ValueError("Expected noisy100 or tiny200")
    if len(paths) != 6 or any(len(row) != 24 for row in paths):
        raise ValueError("Expected six development trajectories of 24 full checks")
    if any(
        isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k <= PANEL
        for row in paths
        for k in row
    ):
        raise ValueError("Validation counts must be integers in 0..6000")
    counts = [list(map(int, row)) for row in paths]
    maxima = [max(row[:16]) for row in counts]
    target = max(FLOORS[task], sorted(maxima)[2])
    first = [next((i for i, k in enumerate(row) if k >= target), None) for row in counts]
    start = min((i for i in first if i is not None), default=None)
    if start is None:
        raise ValueError(f"Calibration failed for {task}: no hit at {target} through update 240")

    # A missing hit leaves the entire suffix eligible. Otherwise exclude the hit itself.
    below = Counter(k for row, end in zip(counts, first, strict=True) for k in row[start:end])
    cuts, scores = {}, {}
    for t in PREFIXES:
        cut = boundaries(PANEL, target, [t])["cutoffs"][0]
        cuts[t] = cut
        units = sum(
            freq * round(float(hypergeom.cdf(cut, PANEL, k, t)) * SCALE)
            for k, freq in below.items()
        )
        scores[str(t)] = (PANEL - t) * units
    prefix = max(PREFIXES, key=lambda t: (scores[str(t)], -t))
    return {
        "task": task,
        "target": target,
        "start": 10 * (start + 1),
        "grid": list(range(10 * (start + 1), 241, 10)),
        "prefix": prefix,
        "cutoff": cuts[prefix],
        "scores": scores,
        "maxima": maxima,
        "first_hits": [None if i is None else 10 * (i + 1) for i in first],
        "below_checks": sum(below.values()),
    }
