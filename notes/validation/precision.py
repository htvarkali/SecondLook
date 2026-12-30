"""Compare binary64 with a proved fixed-point precision on the constructed rows."""

from functools import reduce
from itertools import product
from operator import add
from sys import float_info

from realize import Quadratic


def toward_zero(numerator, denominator):
    return (1 if numerator >= 0 else -1) * (abs(numerator) // denominator)


def compare():
    if float_info.mant_dig != 53:
        raise RuntimeError("Requires binary64 Python floats")
    print("horizon affected traces errors checks magnitude_bits first_error")

    for m in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        # Two edges, vertices numbered 1..m, budget one. Other vertices are isolated.
        h = 161 + 8 * m
        model = Quadratic(h)
        scale = 8 * (h + 1) * model.margin.denominator
        factors = [model.r**j for j in range(1, 9)]
        ratios = [(f.numerator, f.denominator) for f in factors]
        step = float(model.step)
        lam = tuple(map(float, model.diagonal))
        changed = cells = traces = total = 0
        first = None
        # Include terminal filler once. List each distinct possible early trace once.
        patterns = {(h,)}
        for edge in ((1, 3), (1, 4), (2, 4)):
            times = (16 + edge[0], 16 + edge[1], h)
            for hit in (1, 2):
                for signs in product((0, 1), repeat=3):
                    patterns.add((hit, *(t for t, yes in zip(times, signs) if yes)))
        for positive in sorted(patterns):
            trace = tuple(t in positive for t in range(h + 1))
            for rounded in (False, True):
                exact = model.initial(trace, rounded=rounded)
                x = list(map(float, exact))
                fixed = [int(v * scale) for v in exact]
                count = 0
                for t, goal in enumerate(trace):
                    if (sum(fixed) > 0) != goal:
                        raise ArithmeticError("Fixed-point sign mismatch")
                    fixed = [toward_zero(z * a, b) for z, (a, b) in zip(fixed, ratios)]
                    value = reduce(add, x) / 4.0
                    if (value > 0) != goal:
                        if first is None:
                            first = (positive, rounded, t, value)
                        count += 1
                    x = [z - step * (a * z) for a, z in zip(lam, x)]
                cells += h + 1
                traces += 1
                changed += bool(count)
                total += count
        print(h, changed, traces, total, cells, scale.bit_length(), first, flush=True)


if __name__ == "__main__":
    compare()
