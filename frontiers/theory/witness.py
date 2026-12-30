"""Exact null laws indistinguishable from a mixed alternative through a single bit."""
from fractions import Fraction as F
from itertools import permutations

from diagnostics.inference.validate import MIXED, TARGET
from .events import INDEX, endpoint


def matched(mask, target, prices):
    """Return a feasible 3-point law with the same event probability, or None.

    Fix one side of the event at a single atom. Split the other side over two
    atoms to satisfy the exact reference moment. Check oracle feasibility last.
    """
    mass = sum(w for i, w in enumerate(target) if i in mask)
    p = F(mass, sum(target))
    for price in prices:
        _, rows = endpoint(F(price, price+80))
        x, y = zip(*(rows[INDEX[row]] for row in MIXED))
        if p in (0, 1):
            # Here the designs have some zero-probability atoms. Even a null
            # event probability of zero must be matched on exactly the right side.
            for j, k in permutations(range(5), 2):
                if int(j in mask) != p or int(k in mask) != p or y[j] == y[k]:
                    continue
                r = F(-y[k], y[j]-y[k])
                if 0 <= r <= 1 and r*x[j] + (1-r)*x[k] <= 0:
                    probs = [F(0)]*5
                    probs[j], probs[k] = r, 1-r
                    return price, probs
            continue
        for i, j, k in permutations(range(5), 3):
            if (j in mask) != (k in mask) or (i in mask) == (j in mask) or y[j] == y[k]:
                continue
            q = p if i in mask else 1-p
            r = (-q*y[i]-(1-q)*y[k])/(y[j]-y[k])
            if 0 <= r <= 1-q and q*x[i]+r*x[j]+(1-q-r)*x[k] <= 0:
                probs = [F(0)]*5
                probs[i], probs[j], probs[k] = q, r, 1-q-r
                return price, probs
    return None


def check_witness(mask, weights, price, probs):
    """Independently verify by direct costs at every delay threshold."""
    if min(probs) < 0 or sum(probs) != 1:
        raise ValueError("Not a probability vector")
    if sum(probs[i] for i in mask) != F(sum(weights[i] for i in mask), sum(weights)):
        raise ValueError("Mismatched event probability")
    c = sum(p*row[1] for row, p in zip(MIXED, probs))
    s = sum(p*row[2] for row, p in zip(MIXED, probs))
    if not c or not s or c/s != price:
        raise ValueError("Wrong price")
    base = sum(p*(min(t, 10)+4*(t > 10)) for (t, _, _), p in zip(MIXED, probs))
    for cutoff in range(10, 81, 5):
        work = base + sum(p*(t-10) for (t, _, _), p in zip(MIXED, probs) if 10 < t <= cutoff)
        wins = sum(p for (t, _, _), p in zip(MIXED, probs) if t <= cutoff)
        if wins and work <= TARGET*price*wins:
            return
    raise ValueError("Oracle saving is infeasible")


def witnesses(target, prices):
    rows = []
    for bits in range(32):
        mask = {i for i in range(5) if bits & (1 << i)}
        result = matched(mask, target, prices)
        if result is None:
            raise ValueError(f"No witness found for {bits}")
        price, probs = result
        check_witness(mask, target, price, probs)
        rows.append((bits, price, *probs))
    return rows
