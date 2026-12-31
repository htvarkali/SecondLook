"""Verify the inequalities in UPPER.md with rational enclosures only."""

from fractions import Fraction as F
from functools import cache
from math import factorial, isqrt


def arctan(x, n):
    return sum((-1)**k * x**(2*k+1) / (2*k+1) for k in range(n+1))


# Machin's formula. Odd final indices underestimate arctan at these arguments.
PI_LO = 16 * arctan(F(1, 5), 15) - 4 * arctan(F(1, 239), 14)
PI_HI = 16 * arctan(F(1, 5), 14) - 4 * arctan(F(1, 239), 15)
C_LO, C_HI = F('.3989422804014326779'), F('.3989422804014326780')


@cache
def normal(x, cdf):
    """Bound Phi or phi by integrating or evaluating Taylor bounds for exp(-x²/2)."""
    if x < 0:
        lo, hi = normal(-x, cdf)
        return (1-hi, 1-lo) if cdf else (lo, hi)
    assert 0 <= x <= 3
    terms = [(-x*x/2)**k / factorial(k) * (x/(2*k+1) if cdf else 1)
             for k in range(32)]
    bias = F(1, 2) if cdf else F(0)
    assert sum(terms) >= 0
    return bias + C_LO * sum(terms), bias + C_HI * sum(terms[:-1])


def Phi(x):
    return normal(F(x), True)


def phi(x):
    return normal(F(x), False)


def verify_small():
    q = F('.61201')
    assert 2*q * Phi(-q)[0] > phi(q)[1]
    assert q * phi(q)[1] / 2 < F('.10123')
    assert Phi('-2.1164')[0] / (F('.354')**2 + F('.21')**2) > F('.10126')


def verify_shift():
    """Prove V(h) <= Phi(sqrt(4+h²) - 2.3264) on [0, 4.04] and check the tail."""
    z = F('2.3264')
    assert 2 * Phi('-2.02')[0] > Phi(z - F('4.04'))[1]
    for i in range(404):
        left, right = F(i, 100), F(i+1, 100)
        # Round the square root down to a multiple of 10^(-5).
        root_lo = F(isqrt((40000 + i*i)*10**6), 10**5)
        assert root_lo**2 <= 4 + left**2
        assert 2 * Phi(right/2)[1] - 1 < Phi(root_lo - z)[0]


def verify_large():
    assert Phi('.43')[1] < F(2, 3)
    p = F('.749')
    assert Phi('.6736')[0] > p
    verify_shift()
    for i in range(200):
        left, right = F(i, 100), F(i+1, 100)

        # First-look bound. All factors except the Gaussian tail increase.
        r = 1 + right
        upper = (1 + r/2 + r*r/6) * Phi(-left - F('.29'))[1] / p
        assert upper + right*(4-right)/5 < 1

        # Short increments. Bound each coefficient in powers of a-4 below.
        h2 = left**2
        v = 2 * Phi(right/2)[1] - 1
        k = Phi(-3*right/4)[0]
        z = p * (1 + h2/5)
        assert z - v > 0
        assert (8 + h2)*z - 17*v + k*h2 > 0
        assert 4*(4 + h2)*z - 13*(4*v - k*h2) > 0


def main():
    if not __debug__:
        raise RuntimeError("Run the verifier with assertions enabled.")
    assert 2 * PI_HI * C_LO**2 < 1 < 2 * PI_LO * C_HI**2
    assert Phi('-2.3264')[1] < F('.01')
    verify_small()
    verify_large()
    print('Verified the bounds for D <= 0.354 and D >= 2 at alpha >= 0.01.')


if __name__ == '__main__':
    main()
