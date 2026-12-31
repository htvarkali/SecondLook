"""Rational certificates for the two-look separation and priority example."""
from fractions import Fraction as F

from upper import C_LO, C_HI, PI_HI, PI_LO, Phi, phi


def single_upper(d, cap):
    """Check cap*(1+x^2/d^2) - Phi(x-z) > 0 for every x >= 0."""
    z = F("2.32634787")
    assert Phi(-z)[0] > F(".01")
    assert 2*cap/d**2 + 1 < 2
    assert cap*(1 + 16/d**2) > 1

    def lower(x):
        return cap*(1 + x*x/d**2) - Phi(x-z)[1]

    stack = [(F(0), F(4))]
    while stack:
        l, r = stack.pop()
        low = min(lower(l), lower(r))
        assert low > 0
        if low <= (r-l)**2 / 4:
            assert r-l > F(1, 10**8)
            middle = (l+r)/2
            stack.extend(((l, middle), (middle, r)))


def separation():
    d, x, h = map(F, (".38", ".2553", ".13342"))
    g = d*d/(d*d+x*x)
    j = d*d/(d*d+x*x+h*h)
    a, b, c = map(F, ("2.33722677", "2.29510232", ".67772600"))
    assert a > b
    null = Phi(-a)[1] + (Phi(-b)[1]-Phi(-a)[0])*Phi(-c)[1]
    assert null < F(".01")
    first = Phi(x-a)
    total = Phi(x-b)
    p = Phi(h-c)
    reward = g*first[0] + j*(total[0]-first[1])*p[0]
    visits = 1+total[1]-first[0]
    assert reward/visits > F(".01321451")
    assert g*Phi(x-F("2.32634788"))[0] > F(".01321312")
    assert Phi("-2.32634788")[1] < F(".01")
    single_upper(d, F(".01321313"))
    assert 20*(phi(1)[0] - Phi(-1)[1]) > 1


def priority():
    d, p, m, q = map(F, (".35", ".9", ".82", ".99"))
    single_upper(d, F(".013"))
    assert F(".99") * Phi("-2.1164")[0] > F(".10123")*(d*d+F(".21")**2)
    assert 0 < p-m*q < 1-m
    assert 4*d*d*p*(1-p) > F("2.3264")**2*m*q*(1-q)
    assert Phi("-2.3264")[1] < F(".01")
    assert m/10 > 6*F(".013")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    assert 2 * PI_HI * C_LO**2 < 1 < 2 * PI_LO * C_HI**2
    separation()
    priority()
    print("Certified single < 0.01321313, two > 0.01321451, priority example > 6 times uniform.")


if __name__ == "__main__":
    main()
