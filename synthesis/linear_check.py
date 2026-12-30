"""Exact enumeration for the linear-price theorem on small panels."""

from fractions import Fraction as Q
from itertools import combinations

from spending import exact_free, marginal, power


def check(maximum=9):
    print("""# A finite check on image-linear prices

For every panel size from 4 through 9, enumerate all targets, single failing counts and two- or three-look grids. Charge one unit per image, with no extra fee for a look. Solve the sequential decision exactly using the [rational recursion](spending.py), compare with the best single look, and check the stricter finite-panel bound. All comparisons are rational, including the squared comparison for three looks.

| Looks | Level | Instances | Largest ratio | N, T, K | Grid | General bound |
|---|---:|---:|---:|---|---|---:|""")
    for d in (2, 3):
        for a in (Q(1, 100), Q(1, 4)):
            count = 0
            best = None
            for N in range(4, maximum + 1):
                for T in range(1, N):
                    for K in range(T):
                        powers = {n: power(N, T, K, n, a) for n in range(1, N)}
                        for grid in combinations(range(1, N), d):
                            g = {n: N - n for n in grid}
                            G = max(powers[n] * g[n] for n in grid)
                            H = exact_free(N, T, K, g, a)
                            ratio = H / G
                            stronger = a + min(a, 1 - a) / N
                            if not (
                                1 <= ratio <= d and ((d - ratio) / (d - 1)) ** (d - 1) >= stronger
                            ):
                                raise ArithmeticError("Finite-panel bound failed")
                            if T == 1 and G != H:
                                raise ArithmeticError("Singular witness failed")
                            if H > marginal(N, T, K, g, a):
                                raise ArithmeticError("Marginal bound failed")
                            count += 1
                            if best is None or ratio > best[0]:
                                best = ratio, N, T, K, grid
            ratio, N, T, K, grid = best
            print(
                f"| {d} | {a} | {count} | {float(ratio):.6f} | {N}, {T}, {K} | {grid} | {d - (d - 1) * float(a) ** (1 / (d - 1)):.6f} |"
            )
    print("""
The small panels test the implementation. They cannot quantify the uniform asymptotic gap, establish priority or demonstrate training speed. The [proof](LINEAR.md) covers mixtures and general panel sizes. The witness rows here use only single failing counts.""")


if __name__ == "__main__":
    check()
