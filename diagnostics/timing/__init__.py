"""Exact finite-panel opportunity calculations. None denotes a deadline miss."""
from fractions import Fraction
from itertools import accumulate

DEADLINE = 80
TIMES = tuple(range(5, DEADLINE, 5))


def _validate(hits, t, fee):
    if t not in TIMES or fee < 0 or not len(hits):
        raise ValueError("Require a live checkpoint, a nonnegative price and complete starts")
    if any(y is not None and (type(y) is not int or not 0 <= y <= DEADLINE or y % 5) for y in hits):
        raise ValueError("Unexpected hit or censoring code")


def optimum(hits, t, fee):
    """Minimum charged cost per hit if the exact remaining delay is revealed at t."""
    _validate(hits, t, fee)
    early = sum(y is not None and y <= t for y in hits)
    base = sum(y if y is not None and y <= t else t+fee for y in hits)
    delays = sorted(y-t for y in hits if y is not None and y > t)
    choices = (Fraction(base+cost, early+k)
               for k, cost in enumerate(accumulate(delays, initial=0)) if early+k)
    return min(choices, default=None)


def residual(hit, t, fee, target):
    """Minimum of work minus target times success on a single start."""
    if hit is None:
        return t+fee
    return min(hit-target, t) + fee*(hit > t)


def delay_terms(hits, t, later, fee, target):
    """Competing contributions to the change in total residual. All rows are paired."""
    _validate(hits, t, fee)
    if later not in TIMES or later <= t or target < 0:
        raise ValueError("Require a later checkpoint and nonnegative target")
    extra = sum(later-t if y is None else min(later-t, max(0, y-target-t)) for y in hits)
    avoided = fee*sum(y is not None and t < y <= later for y in hits)
    return extra, avoided


def ceiling(hits, t, target):
    """Largest compulsory survivor price compatible with target, negative if infeasible."""
    _validate(hits, t, 0)
    q = sum(y is None or y > t for y in hits)
    if not q or not any(y is not None for y in hits):
        return None
    return -Fraction(sum(residual(y, t, 0, target) for y in hits), q)
