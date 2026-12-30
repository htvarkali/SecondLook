"""Random routing with the probability fixed on the source tuning cohort."""
from fractions import Fraction

import numpy as np

from diagnostics.policies.policy import T
from .comparisons.benchmark import _crossing, _pct, _ratio


def rate(bundle, tune_rows):
    """Return JSON-safe [gated, live] using only the source's cheap prefix."""
    policy = bundle.primary
    live = []
    for row in tune_rows:
        if (row["cell"] != policy.cell or row["target"] != policy.target
                or row.get("split", "tune") != "tune"):
            raise ValueError("Expected source tuning rows")
        if row["hit"] is None or row["hit"] > T:
            live.append(row["cheap"])
    if not live:
        return [0, 0]
    _, gate = policy.screen(np.asarray(live, dtype=float))
    return [int(np.count_nonzero(gate)), len(live)]


def controls(scores, counts):
    """Mix deterministic totals at a fixed source rate, then form ratios."""
    if len(counts) != 2 or any(type(k) is not int for k in counts) or not 0 <= counts[0] <= counts[1]:
        raise ValueError("Expected two integer counts with 0 <= selected <= live")
    p = Fraction(*counts) if counts[1] else Fraction(0)
    by_name = {row["method"]: row for row in scores}
    required = {"Cheap", "Wait", "Paid", "PaidControl", "WaitAll"}
    if len(by_name) != len(scores) or not required <= by_name.keys():
        raise ValueError("Expected one complete set of method summaries")
    cheap = by_name["Cheap"]
    for r in scores:
        if any(r[key] != cheap[key] for key in ("source", "cell", "target", "cutoff", "n")):
            raise ValueError("Mixed source or scoring cohorts")
    baseline = _ratio(cheap["spend"], Fraction(cheap["solves"]))
    wait = by_name["Wait"]
    delayed = _ratio(wait["spend"], Fraction(wait["solves"]))
    output = []
    for full, name in (("Paid", "FrozenRandom"), ("PaidControl", "FrozenRandomControl"),
                       ("WaitAll", "FrozenRandomWait")):
        arm = by_name[full]
        # Both deterministic policies keep early hits, so their mixture does too.
        mixed = {key: (1-p)*Fraction(cheap[key])+p*Fraction(arm[key])
                 for key in ("routed", "bought", "solves", "foregone", "spend", "work")}
        totals = dict(cost=mixed["spend"], success=mixed["solves"], bought=mixed["bought"])
        cost = _ratio(mixed["spend"], mixed["solves"])
        row = dict(cheap, method=name, cost=None if cost is None else float(cost),
                   vs_cheap_pct=_pct(cost, baseline), vs_wait_pct=_pct(cost, delayed),
                   fee_tie_cheap=_crossing(totals, baseline), fee_tie_wait=_crossing(totals, delayed))
        row.update({key: float(value) for key, value in mixed.items()})
        output.append(row)
    return output
