"""Integer certificates for the archived panels with t(h) = h/N + r.

Run from the repository root. The search writes JSON to stdout, diagnostics
to stderr. Rechecking a witness uses no floating-point optimizer.

  python -B synthesis/price/affine.py --find > synthesis/price/affine_certificate.json
  python -B synthesis/price/affine.py

Each paid look costs r. Only a correct rejection earns 1 - n/N + r.
The net score thus decreases in r since at most one reward is possible
and at least one look is paid. The initial length is fixed or subject
to a risk cap conditional on that choice. This permits one Lagrange
multiplier per possible initial length, ordered as in certify.LENGTHS.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import certify as c


WITNESS = Path(__file__).with_name("affine_certificate.json")
FACTORS = (1011, 1020, 1030, 1040, 1050, 1075, 1100, 1125, 1150, 1175,
           1200, 1225, 1250, 1300, 1400, 1500, 1750, 2000)


def baseline(total, rows):
    """Floor the best feasible Q * (1-n/N) * s / (1-s).

    s is the population probability of a correct rejection. Optimize the
    affine threshold itself over lengths, not the original linear reward.
    """
    best = None
    for n, row in rows.items():
        _, _, cutoff, num, den = c.baseline(total, {n: row})
        fail = row[2].tolist()
        s = sum(fail[:cutoff])
        if cutoff < len(fail):
            s += fail[cutoff] * num // den
        if s >= c.Q:
            raise ArithmeticError("Single-look threshold is infinite")
        floor = (total - n) * s * c.Q // (total * (c.Q - s))
        candidate = (floor, n, cutoff, num, den, s)
        if best is None or candidate > best:
            best = candidate
    if best is None or best[0] <= 0:
        raise ArithmeticError("No positive single-look threshold certified")
    return best


def normalized_terms(total, rows, price):
    """Divide all rewards and charges by 1 + price/Q.

    For a proposed r = price/Q the normalized charge is price/(Q+price).
    The normalized reward is 1 - n Q / (N (Q+price)). Integer rounding
    of charges is down, and of rewards is up. Use Python integers before
    converting the bounded results to int64, even when price exceeds Q.
    """
    if type(price) is not int or price < 0:
        raise ValueError("Expected a nonnegative integer price")
    den = c.Q + price
    terms = {}
    for n, (null, _, _, failure, full) in rows.items():
        a, b = total * den - n * c.Q, total * den
        reward = np.array([(a * f + b - 1) // b for f in failure.tolist()], np.int64)
        charge = np.array([price * f // den for f in full.tolist()], np.int64)
        terms[n] = null, reward, charge
    return price * c.Q // den, terms


def upper_by_start(total, rows, price, multipliers):
    """Upper bounds on normalized net score times Q, one per fixed start.

    Each column uses one multiplier/M for the *normalized* optimization.
    It is constant across all follow-up decisions within the chosen rule.
    Later values are nonnegative and sum to at most 2Q per column (checked).
    Hence every bridge product is at most 2Q^2, even before rounding.
    """
    starts = sorted(rows)
    if len(multipliers) != len(starts) or any(
            type(x) is not int or not 0 <= x <= 100 * c.M for x in multipliers):
        raise ValueError("One bounded integer multiplier per initial length required")
    charge, terms = normalized_terms(total, rows, price)
    lam = np.array(multipliers, np.int64)
    later = {}
    bounds = [0] * len(starts)
    for i in reversed(range(len(starts))):
        n = starts[i]
        null, reward, pay = terms[n]
        # At n only columns for starts <= n can still be needed.
        j = i + 1
        penalty = (null[:, None] * lam[:j]) // c.M
        v = np.maximum(reward[:, None] - penalty, 0)
        for m, after in later.items():
            product = c.bridge(n, m, len(null)) @ after[:, :j]
            future = (product + c.Q - 1) // c.Q
            np.maximum(v, future - pay[:, None], out=v)
        mass = v.sum(axis=0)
        if np.any(mass > 2 * c.Q):
            raise ArithmeticError("Bound too large for subsequent matrix products")
        later[n] = v
        risk = (multipliers[i] * c.CAP + c.M - 1) // c.M
        bounds[i] = int(mass[i]) - charge + risk
    return bounds


def search_multipliers(total, rows, price):
    """Search each convex dual using simultaneous ternary searches.

    Restrict the floating-point search to cells with nonzero lower failure
    or null mass. All omitted cells return in the full integer verification.
    """
    charge, terms = normalized_terms(total, rows, price)
    starts = sorted(rows)
    keep = {n: np.flatnonzero((row[0] > 0) | (row[2] > 0)) for n, row in rows.items()}
    reduced = {n: tuple(v[keep[n]].astype(float)[:, None] for v in terms[n])
               for n in starts}
    bridge = {(n, m): c.bridge(n, m, len(rows[n][0]))[np.ix_(keep[n], keep[m])] / c.Q
              for n in starts for m in starts if m > n}

    def scores(lam):
        later = {}
        out = np.empty(len(starts))
        for i in reversed(range(len(starts))):
            n = starts[i]
            null, reward, pay = reduced[n]
            j = i + 1
            v = np.maximum(reward - null * lam[:j], 0.)
            for m, after in later.items():
                np.maximum(v, bridge[n, m] @ after[:, :j] - pay, out=v)
            out[i] = v[:, i].sum() + lam[i] * c.CAP - charge
            later[n] = v
        return out

    left = np.zeros(len(starts))
    right = np.full(len(starts), charge / c.CAP)
    best_lam = left.copy()
    best_score = scores(left)
    for _ in range(40):
        a, b = (2 * left + right) / 3, (left + 2 * right) / 3
        sa, sb = scores(a), scores(b)
        for lam, score in ((a, sa), (b, sb)):
            better = score < best_score
            best_lam[better] = lam[better]
            best_score[better] = score[better]
        left, right = np.where(sa > sb, a, left), np.where(sa > sb, right, b)
    return [int(round(x * c.M)) for x in best_lam]


def certify_factor(total, rows, witness=None):
    """Find or recheck a sufficient factor, without claiming optimality."""
    floor, n, cutoff, num, den, s = baseline(total, rows)
    factors = FACTORS if witness is None else (witness["factor_milli"],)
    for factor in factors:
        if type(factor) is not int or factor not in FACTORS:
            raise ValueError("Unrecognized factor")
        price = factor * floor // 1000
        lam = (search_multipliers(total, rows, price) if witness is None
               else witness["multipliers"])
        upper = upper_by_start(total, rows, price, lam)
        if max(upper) < 0:
            return dict(floor=floor, length=n, cutoff=cutoff, numerator=num,
                        denominator=den, correct_floor=s, factor_milli=factor,
                        price=price, multipliers=lam, normalized_slack=-max(upper))
    raise ArithmeticError("No tested affine bound was certified")


def main(args):
    if args not in ([], ["--find"]):
        raise SystemExit("usage: affine.py [--find]")
    expected = None if args else json.loads(WITNESS.read_text())
    results = {}
    for name, T, counts in c.workloads():
        rows = c.mixtures(c.N, T, counts, c.LENGTHS)
        record = certify_factor(c.N, rows, None if args else expected[name])
        record.update(checks=len(counts), sha256=sha256(json.dumps(counts).encode()).hexdigest())
        results[name] = record
        print(name, "factor <=", str(record["factor_milli"]) + "/1000",
              "normalized slack", str(record["normalized_slack"]) + "/" + str(c.Q),
              file=sys.stderr if args else sys.stdout, flush=True)
    if len(results) != 12:
        raise ValueError("Incomplete workload set")
    if args:
        print(json.dumps(results, indent=2))
    elif expected != results:
        raise ValueError("Stored witness does not match reconstructed affine bounds")
    else:
        worst = max(row["factor_milli"] for row in results.values())
        print(f"Verified all 12 affine ratios at most {worst}/1000.")


if __name__ == "__main__":
    main(sys.argv[1:])
