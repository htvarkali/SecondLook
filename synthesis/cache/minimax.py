"""Rational primal and dual certificates for the six-item game in MINIMAX.md."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb

N, A, E = 6, 1, 2
D = N - A
RISK = F(1, 100)
MINIMUM = F(3, 4)
GRID = (3, 4, 6)
FEE = F(1, 10)


def cost(u, v):
    return v-u+FEE


def word(size, errors, draws, observed):
    """Probability of one specified ordered bit string under uniform sampling."""
    remaining = errors-observed
    if observed < 0 or observed > draws or not 0 <= remaining <= size-draws:
        return F(0)
    return F(comb(size-draws, remaining), comb(size, errors))


def law(failure_group=MINIMUM, pass_group=F(1)):
    """Expected stratum counts for one failure and one terminal pass."""
    if not MINIMUM <= failure_group <= 1 or not 0 <= pass_group <= 1:
        raise ValueError("Infeasible placement law")
    return {(4, 0): 1-failure_group, (4, 1): failure_group,
            (2, 0): 1-pass_group, (2, 1): pass_group}


def lower(first, q, multipliers=(0, 0), *, one=False, target=0):
    """Dual bound for cost minus target times verified hits.

    The two multipliers price the (k,c)=(2,0),(2,1) risks. All others
    are zero. Only reference-endpoint charges are billed in this game.
    """
    if first not in GRID or len(multipliers) != 2 or min(multipliers) < 0:
        raise ValueError("Bad first length or risk prices")
    if q != law(q[4, 1], q[2, 1]):
        raise ValueError("Bad expected stratum counts")

    @lru_cache(None)
    def value(c, j, x):
        if j == D:
            return F(0)
        h = word(D, 2-c, j, x)
        w = q[2, c]*h + q[4, c]*word(D, 4-c, j, x)
        reject = (multipliers[c]+target*q[2, c])*h
        options = [reject]
        for length in GRID:
            v = length-A
            if v <= j or (one and length != N):
                continue
            future = sum(comb(v-j, y)*value(c, v, x+y) for y in range(v-j+1))
            options.append(w*cost(A+j, length) + future)
        return min(options)

    b = first-A
    total = sum(comb(b, x)*value(c, b, x) for c in (0, 1) for x in range(b+1))
    return 2*cost(0, first) + total - RISK*sum(multipliers) - target


def controller(k, c, rates=(RISK, RISK)):
    """Primal adaptive rule. Return expected charge and rejection probability."""
    if min(rates) < 0 or max(rates) > RISK:
        raise ValueError("Risk outside the cap")
    bill, reject = cost(0, 3), F(0)
    for x in range(3):
        p = comb(2, x)*word(D, k-c, 2, x)
        observed = c+x
        if observed > E:
            reject += p
        elif observed < E:
            bill += p*cost(3, 6)
        else:
            stop = (10 if c == 0 else F(5, 2))*rates[c]
            cross = comb(2, x)*word(D, k-c, 3, x+1)
            reject += p*stop + (1-stop)*cross
            bill += (1-stop)*(p*cost(3, 4) + (p-cross)*cost(4, 6))
    return bill, reject


def single(k, c, risk=RISK):
    """Primal one-look rule, reading four items."""
    reject = F(0)
    for x in range(4):
        observed = c+x
        chance = F(1) if observed > E else F(0)
        if observed == E:
            chance = risk / (F(3, 10) if c == 0 else F(3, 5))
        reject += comb(3, x)*word(D, k-c, 3, x)*chance
    return cost(0, 4) + (1-reject)*cost(4, 6), reject


def upper(rule, *, ratio=False):
    """Check all passing patterns by count and all placement vertices."""
    for k in range(E+1):
        for c in range(min(k, A)+1):
            if rule(k, c)[1] > RISK:
                raise ArithmeticError("Unprotected pass")
    values = []
    for f in (MINIMUM, F(1)):
        for p in (F(0), F(1)):
            q = law(f, p)
            bill = sum(w*rule(k, c)[0] for (k, c), w in q.items())
            hits = sum(q[2, c]*(1-rule(2, c)[1]) for c in (0, 1))
            values.append(bill/hits if ratio else bill)
    return max(values)


def residual(z):
    """The larger root in (10.95, 10.96) is the exact minimax ratio."""
    return (F("10.9625")-z)*(z-F("3.2")) - F("0.081")


def ratio_certificate():
    """Verify the affine and concavity witnesses, using rational endpoints only."""
    for u in (F(0), F(1)):
        weights = F("2.7")+F("3.2")*u, F("2.025")+F("3.2")*(1-u)
        q = law(pass_group=1-u)
        # Undo the subtracted risk budget. These are penalties only.
        bills = tuple(lower(i,q,weights)+RISK*sum(weights) for i in GRID)
        expected = F("10.9625")-F("0.03")*u, F("11.0875"), F("12.2")
        if bills != expected:
            raise ArithmeticError("Dual interpolation endpoint failed")
    for a in (F(0), RISK):
        rates = a, F(0)
        if (controller(2,0,rates) != (F("6.21")-F("3.2")*a,a)
                or controller(2,1,rates) != (F("6.24"),0)
                or controller(4,0,rates)[0] != F("5.42")-F("10.8")*a
                or controller(4,1,rates)[0] != F("4.49")):
            raise ArithmeticError("Primal interpolation endpoint failed")
        upper(lambda k,c:controller(k,c,rates),ratio=True)
    lo, hi = F("10.95"), F("10.96")
    if not (residual(lo)>0>residual(hi)):
        raise ArithmeticError("Could not isolate the larger root")
    for _ in range(42):
        mid = (lo+hi)/2
        if residual(mid)>0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def certify():
    q = law()
    adaptive = (F(27, 10), F(209, 40))
    immediate = (F(93, 20), F(527, 80))
    second = (F(21, 20), F(231, 80))
    results = {}
    for key, one, prices, rule in (("adaptive", False, adaptive, controller),
                                   ("one", True, immediate, single)):
        bounds = tuple(lower(i, q, mu, one=one)
                       for i, mu in zip(GRID, (prices, second, (0, 0)), strict=True))
        if min(bounds) != upper(rule):
            raise ArithmeticError("Primal and dual differ")
        results[key] = bounds
    results["ratio_lower"], results["ratio_upper"] = ratio_certificate()
    candidate = F("11.0875")
    placement = law(pass_group=F(1, 2))
    bounds = tuple(lower(i, placement, one=True, target=candidate) for i in GRID)
    if min(bounds) != 0 or upper(lambda k,c:single(k,c,risk=F(0)),ratio=True) != candidate:
        raise ArithmeticError("One-look ratio certificate failed")
    results["one_look_ratio"] = candidate
    return results


if __name__ == "__main__":
    for key, value in certify().items():
        if isinstance(value, tuple):
            print(key, [float(v) for v in value])
        else:
            print(key, float(value))
