"""Integer audit of a single paired cell. Never reads wave data or selects hypotheses."""
from fractions import Fraction
from math import gcd, isqrt, prod
from numbers import Integral

if __package__:
    from .pilot import D, T, support
else:
    from pilot import D, T, support

PRECISION = 1 << 40


def lower_bound(group, *, refined=True, h=4, t=T):
    """Conservative rational e-value for rho=17/20 and the default paired directions.

    Endpoint products use integers. Round down only once per bet, before mixing.
    This is deliberately slower than the log implementation for simulations.
    """
    alphabet = support()
    if (not group or not set(group) <= set(alphabet)
            or any(not isinstance(k, Integral) or k < 1 for k in group.values())
            or t not in range(5, D, 5) or h not in (0, 4)):
        raise ValueError("Invalid observations or unsupported certificate settings")
    h, t = int(h), int(t)
    counts = [(alphabet.index(row), int(k)) for row, k in group.items()]
    n = sum(k for _, k in counts)
    m = 8*(isqrt(n-1)+1) if refined else 128
    bets = [(a, 100) for a in (5, 15, 35, 60, 85, 97)]
    if refined:
        bets.append((1, 8*(isqrt(isqrt(n-1))+1)))
    scale = 20*D*m*32

    def endpoints(j):
        # These are X and Y multiplied by 20 D m. Project with integer weights.
        w = 20*(m-j)
        pairs = []
        for hit, cost, solved in alphabet:
            x = w*(min(hit, t) + h*(hit > t))
            if hit <= D:
                x -= max(0, 17*j*D - w*max(hit-t, 0))
            y = 20*j*D*solved - w*cost
            pairs.append((x, y))
        return [[(32-k)*x + k*y for x, y in pairs] for k in range(33)]

    # Only the order of exact arithmetic depends on the empirical ratio.
    # Every term is positive, so partial sums above the incumbent cannot win.
    cost = sum(alphabet[i][1]*k for i, k in counts)
    wins = sum(alphabet[i][2]*k for i, k in counts)
    center = (cost*m) // (cost+D*wins)
    directions = (0, 32, *range(1, 32))
    minimum = None
    for j in sorted(range(m), key=lambda index: abs(index-center)):
        left, right = endpoints(j), endpoints(j+1)
        total = 0
        for direction in directions:
            first, last = left[direction], right[direction]
            # norm = max(10^-5, -min(Z)) expressed over denominator scale*100000.
            risk = max(scale, -100000*min(min(first), min(last)))
            for numerator, denominator in bets:
                base, slope = denominator*risk, numerator*100000
                common = gcd(base, slope)
                base, slope = base//common, slope//common
                wealth = min(prod((base + slope*z[i])**k for i, k in counts)
                             for z in (first, last))
                total += (PRECISION*wealth) // base**n
                if minimum is not None and total >= minimum:
                    break
            if minimum is not None and total >= minimum:
                break
        minimum = total if minimum is None else min(total, minimum)
    return Fraction(minimum, PRECISION*33*len(bets))
