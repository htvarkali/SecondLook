"""Exact sign traces along gradient descent on a fixed diagonal quadratic."""

from fractions import Fraction
from math import lcm


class Quadratic:
    """One objective, learning rate and validation rule for an entire horizon."""

    dimension = 8

    def __init__(self, horizon):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Expected a positive integer horizon")
        self.horizon = horizon
        self.step = Fraction(1, horizon + 1)
        self.r = 1 - self.step
        self.diagonal = tuple(
            (horizon + 1) * (1 - self.r**j) for j in range(1, self.dimension + 1)
        )
        self.margin = Fraction(1, 1536 * (6 * (horizon + 1)) ** 7)

    def initial(self, bits, *, rounded=False):
        """Encode a binary trace in the coefficients of x through x**8."""
        bits = tuple(bits)
        if len(bits) != self.horizon + 1 or any(
            type(b) not in (bool, int) or b not in (0, 1) for b in bits
        ):
            raise ValueError("Expected one binary value per grid time")
        flips = [t for t in range(self.horizon) if bits[t] != bits[t + 1]]
        if len(flips) >= self.dimension:
            raise ValueError("At most seven sign changes are supported")

        # The missing constant term supplies the common factor x.
        coeff = [Fraction(1 if bits[0] else -1, 128)]
        for t in flips:
            root = (self.r**t + self.r ** (t + 1)) / 2
            expanded = [Fraction(0)] * (len(coeff) + 1)
            for j, c in enumerate(coeff):
                expanded[j] -= root * c
                expanded[j + 1] += c
            coeff = expanded
        coeff.extend([Fraction(0)] * (self.dimension - len(coeff)))
        if rounded:
            # Fraction.__int__ truncates toward zero even for negative values.
            scale = 4 * self.margin.denominator
            return tuple(Fraction(int(c * scale), scale) for c in coeff)
        return tuple(coeff)

    def scores(self, theta):
        """Yield exact (numerator, positive denominator) scores without reducing.

        Use common denominators for both the state and the GD update. This
        avoids a large GCD at every coordinate of every time step.
        """
        theta = tuple(theta)
        if len(theta) != self.dimension or any(
            not isinstance(c, (int, Fraction)) for c in theta
        ):
            raise ValueError("Expected eight rational coordinates")
        scale = lcm(*(c.denominator for c in theta))
        state = [int(c * scale) for c in theta]
        factors = [1 - self.step * alpha for alpha in self.diagonal]
        base = lcm(*(f.denominator for f in factors))
        multiplier = [int(f * base) for f in factors]
        yield sum(state), 4 * scale
        for _ in range(self.horizon):
            state = [x * m for x, m in zip(state, multiplier)]
            scale *= base
            yield sum(state), 4 * scale
