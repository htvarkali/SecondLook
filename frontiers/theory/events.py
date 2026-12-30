"""Optimized event-probability bounds. Floating point proposes, integers certify."""
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import log

import numpy as np
from scipy.optimize import linprog

from diagnostics.inference.pilot import D, T, support

ALPHABET = tuple(support())
INDEX = {state: i for i, state in enumerate(ALPHABET)}
SCALE = 10**8


def endpoint(u):
    """Exact integer coefficients for X, Y at u. Both use the same denominator."""
    j, m = u.numerator, u.denominator
    w = 20*(m-j)
    rows = []
    for hit, cost, solved in ALPHABET:
        x = w*(min(hit, T) + 4*(hit > T))
        if hit <= D:
            x -= max(0, 17*j*D - w*max(hit-T, 0))
        y = 20*j*D*solved - w*cost
        rows.append((x, y))
    return 20*D*m, rows


@dataclass(frozen=True)
class Certificate:
    left: Fraction
    right: Fraction
    event: frozenset
    lam: int
    mu: int
    bound: Fraction


def _verify(coefficients, mask, lam, mu):
    if lam < 0:
        raise ValueError("Negative cost multiplier")
    caps = []
    for denominator, rows in coefficients:
        base = SCALE*denominator
        maximum = max(a*base - lam*x - mu*y for a, (x, y) in zip(mask, rows))
        caps.append(Fraction(maximum, base))
    # A negative maximum proves no feasible witness in this interval.
    return min(Fraction(1), max(Fraction(0), *caps))


def verify(cert):
    """Check one event and both endpoints with rational arithmetic only."""
    if not (all(isinstance(x, Fraction) for x in (cert.bound, cert.left, cert.right))
            and 0 <= cert.left < cert.right <= 1 and cert.event <= INDEX.keys()
            and type(cert.lam) is int and type(cert.mu) is int):
        raise ValueError("Invalid certificate")
    mask = [int(row in cert.event) for row in ALPHABET]
    coefficients = [endpoint(v) for v in (cert.left, cert.right)]
    return cert.bound == _verify(coefficients, mask, cert.lam, cert.mu)


def optimize(left, right, event):
    """Minimize an endpoint epigraph, then certify the proposed multipliers exactly."""
    event = frozenset(event)
    if not event <= INDEX.keys() or not (0 <= left < right <= 1):
        raise ValueError("Invalid event or interval")
    left, right = Fraction(left), Fraction(right)
    mask = [int(row in event) for row in ALPHABET]
    coefficients = [endpoint(v) for v in (left, right)]
    matrix = np.array([[x/d, y/d, 1.] for d, rows in coefficients for x, y in rows])
    proposal = linprog([0., 0., 1.], A_ub=-matrix, b_ub=-np.array(mask*2),
                       bounds=((0, None), (None, None), (0, 1)), method="highs")
    if not proposal.success or not np.isfinite(proposal.x).all():
        raise ArithmeticError("LP proposal failed")
    lam = max(0, round(float(proposal.x[0])*SCALE))
    mu = round(float(proposal.x[1])*SCALE)
    return Certificate(left, right, event, lam, mu, _verify(coefficients, mask, lam, mu))


def cover_check(cover):
    """Require a complete, ordered, gap-free cover of the population price range."""
    cursor = Fraction(0)
    for cert in cover:
        if cert.left != cursor or not verify(cert):
            raise ValueError("Incomplete cover or unsound certificate")
        cursor = cert.right
    if cursor != 1:
        raise ValueError("Missing upper price range")


def single_event(event, leaves=32):
    """Subdivide the interval with largest remaining upper bound."""
    if leaves < 1:
        raise ValueError("Need at least one interval")
    heap = []

    def add(left, right):
        cert = optimize(left, right, event)
        heappush(heap, (-cert.bound, left, cert))

    add(Fraction(0), Fraction(1))
    while len(heap) < leaves:
        _, left, cert = heappop(heap)
        mid = (left+cert.right)/2
        add(left, mid)
        add(mid, cert.right)
    return [cert for _, _, cert in sorted(heap, key=lambda item: item[1])]


def separation(p, q):
    """One-sided Bernoulli KL for design only. Not used for calibration."""
    if p <= q:
        return 0.
    if q == 0:
        return float("inf")
    if p == 1:
        return -log(float(q))
    return float(p)*log(float(p/q)) + float(1-p)*log(float((1-p)/(1-q)))


def design(rows, weights, m=32):
    """Choose one event per interval from a small, independent design law."""
    if (m < 1 or len(rows) != len(weights) or not set(rows) <= INDEX.keys()
            or len(set(rows)) != len(rows) or not sum(weights)
            or any(type(w) is not int or w < 0 for w in weights)):
        raise ValueError("Malformed design law")
    states = [(r, w) for r, w in zip(rows, weights) if w]
    if len(states) > 8:
        raise ValueError("Exhaustive enumeration is restricted to small design alphabets")
    options = []
    for bits in range(1, 1 << len(states)):
        event = frozenset(r for i, (r, _) in enumerate(states) if bits & (1 << i))
        p = Fraction(sum(w for r, w in states if r in event), sum(weights))
        options.append((event, p))
    chosen = []
    for i in range(m):
        candidates = []
        for event, p in options:
            cert = optimize(Fraction(i, m), Fraction(i+1, m), event)
            candidates.append((separation(p, cert.bound), p-cert.bound, cert))
        chosen.append(max(candidates, key=lambda item: item[:2])[2])
    return chosen


def critical(n, q, alpha=Fraction(1, 20)):
    """Smallest k with Pr[Bin(n,q) >= k] <= alpha, or n+1. No float tails."""
    if (type(n) is not int or n < 1 or not isinstance(q, (int, Fraction))
            or not isinstance(alpha, Fraction) or not 0 <= q <= 1 or not 0 < alpha < 1):
        raise ValueError("Invalid binomial input")
    if not q:
        return 1
    if q == 1:
        return n+1
    a, b = q.numerator, q.denominator-q.numerator
    threshold = (a+b)**n * alpha.numerator // alpha.denominator
    term, tail = a**n, 0
    for k in range(n, -1, -1):
        tail += term
        if tail > threshold:
            return k+1
        term = term*k*b // ((n-k+1)*a)
    raise ArithmeticError("Invalid binomial recurrence")


def thresholds(cover, n):
    """All intervals must reject. Collapse duplicates to the most demanding bound."""
    cover = tuple(cover)
    cover_check(cover)
    unique = {}
    for cert in cover:
        unique[cert.event] = max(cert.bound, unique.get(cert.event, Fraction(0)))
    return {event: critical(n, q) for event, q in unique.items()}
