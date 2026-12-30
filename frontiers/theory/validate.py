"""Synthetic proofs and operating characteristics. No experiment archives or RNG."""
from argparse import ArgumentParser
from fractions import Fraction as F
from functools import lru_cache
from itertools import groupby
from math import comb
import csv
import sys

from diagnostics.inference.validate import (
    BINARY, BINARY_LAWS, MIXED, MIXED_LAWS, SIZES, binomial_counts, formatted, oracle_ratio,
)
from .events import SCALE, cover_check, design, optimize, single_event, thresholds
from .witness import witnesses

HIT = frozenset({(20, 20, 1), (25, 25, 1)})
LOW = frozenset(MIXED[1:4])
MID = frozenset(MIXED[:4])
HIGH = frozenset(MIXED[:3])


def compressed(cover):
    """Use one multiplier pair per contiguous run of identical events."""
    result = []
    for event, block in groupby(cover, key=lambda c: c.event):
        group = list(block)
        result.append(optimize(group[0].left, group[-1].right, event))
    return result


@lru_cache(maxsize=512)
def split_tails(n, warned, late):
    """Integer numerators for Pr[number of warnings <= w] conditional on these n."""
    terms = [late**n]
    term = terms[0]
    for w in range(1, n+1):
        term = term*(n+1-w)*warned // (w*late)
        terms.append(terms[-1]+term)
    return terms


def mixed_rate(n, weights, rules):
    """Sum the exact four-category multinomial rejection region."""
    if set(rules) != {LOW, MID, HIGH}:
        raise ValueError("Unexpected event family")
    early, late1, late2, warned, full = weights
    late = late1+late2
    rejection_mass = 0
    # f is an 80-cost miss. e is an early hit. w is a 10-cost miss.
    # Given f and e, the remaining mass splits between w and late hits.
    for f in range(n-rules[MID]+1):
        if f and not full:
            continue
        f_mass = comb(n, f)*full**f
        for e in range(n-f-rules[LOW]+1):
            remaining = n-f-e
            w_max = min(remaining, n-f-rules[HIGH])
            inner = split_tails(remaining, warned, late)[w_max] if w_max >= 0 else 0
            rejection_mass += f_mass*comb(n-f, e)*early**e*inner
    return F(rejection_mass, sum(weights)**n)


def exact_rate(n, rows, weights, rules):
    if (rows == MIXED and HIT in rules) or (rows == BINARY and HIT not in rules):
        return F(0)  # At least one required event is absent on this entire alphabet.
    if rows == MIXED:
        return mixed_rate(n, weights, rules)
    return F(sum(binomial_counts(n, weights)[rules[HIT]:]), sum(weights)**n)


def verify_impossibility():
    for name, prices in [("mixed_warn_some", (80,)), ("mixed_warn_all", range(5, 301, 5))]:
        for record in witnesses(MIXED_LAWS[name], prices):
            yield (name, *record)


def validation():
    if len(list(verify_impossibility())) != 64:
        raise ArithmeticError("Incomplete witness family")
    single = single_event(HIT, leaves=32)
    cap = max(c.bound for c in single)
    if not F(54, 61) <= cap < F(54, 61)+F(1, 10**7):
        raise ArithmeticError("Binary certificate misses sharp benchmark")
    trained = design(MIXED, MIXED_LAWS["mixed_warn_all"], m=64)
    compact = compressed(trained)
    if len(compact) != 3:
        raise ArithmeticError("Unexpected optimizer output")
    for n in SIZES:
        rules = [thresholds(c, n) for c in (single, compact, trained)]
        for rows, laws in [(BINARY, BINARY_LAWS), (MIXED, MIXED_LAWS)]:
            for name, weights in laws.items():
                rates = [exact_rate(n, rows, weights, rule) for rule in rules]
                yield (name, n, str(oracle_ratio(rows, weights)), rules[0][HIT],
                       *(r[event] for r in rules[1:] for event in (LOW, MID, HIGH)),
                       *map(formatted, rates))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--witnesses", action="store_true")
    parser.add_argument("--certificates", action="store_true")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    if args.witnesses:
        out.writerow(["law", "event_mask", "reference", "early", "late55", "late70", "warn", "miss"])
        out.writerows(verify_impossibility())
    elif args.certificates:
        grid = design(MIXED, MIXED_LAWS["mixed_warn_all"], m=64)
        out.writerow(["design", "left", "right", "event", "lambda", "mu", "bound"])
        for name, cover in [("binary", single_event(HIT)), ("compact", compressed(grid)), ("grid", grid)]:
            cover_check(cover)
            for c in cover:
                out.writerow([name, c.left, c.right, sorted(c.event), F(c.lam, SCALE),
                              F(c.mu, SCALE), c.bound])
    else:
        out.writerow(["law", "n", "true_ratio", "binary_k", "compact_low", "compact_mid",
                      "compact_high", "grid_low", "grid_mid", "grid_high",
                      "binary_power_or_size", "compact_power_or_size", "grid_power_or_size"])
        out.writerows(validation())
