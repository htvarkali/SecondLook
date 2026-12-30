# A numerical bound at 1% risk on the actual prefix grid

For a panel of 6,000 images, charge exactly one unit per scored image. Intermediate decisions cost nothing. The allowed lengths are 512, 1,024, …, 5,632. Fix the target and a subset of these lengths. For each **distribution of failing counts** from zero through target minus one, one common policy serves all those counts. The denominator is the largest expected saving from a single look with its own 1% level. The numerator grants all sequential stopping rules at that level on the same subset.

| Target | Looks | Grids certified | Universal factor | Certified factor at most | Grid with largest certificate |
|---:|---:|---:|---:|---:|---|
| 486 | 3 | 165 | 2.80000 | 2.48199 | 512, 4608, 5632 |
| 486 | 11 | 1 | 4.69043 | 3.18830 | All |
| 117 | 3 | 165 | 2.80000 | 2.48199 | 512, 4608, 5632 |
| 117 | 11 | 1 | 4.69043 | 3.18059 | All |

Each row reports the largest certified **upper bound**, rounded upward, across the grids considered. It is not a measured ratio, a tightness assertion or a bound for arbitrary observation lengths. Since a shared one-look budget can only improve the denominator, the same ceiling covers that comparison. The absolute difference in time may be small even when the ratio is large.

## Why a finite certificate covers all mixtures

For grid lengths $n_i$ put $g_i=N-n_i$, $g_{d+1}=0$. Let $P_{ki}$ be the exact best power at count $k$ of a test at length $n_i$, including a randomized boundary. Its lower-tail rule is simultaneously best for all failures. As shown in the [sequential proof](SPENDING.md), the best sequential reward at a given failure cannot exceed $b_k=\sum_i(g_i-g_{i+1})P_{ki}$. Write $A_{ki}=g_iP_{ki}$. Find nonnegative $u_i$ satisfying

$$
\sum_i A_{ki} u_i\ge b_k \quad\text{for every }0\le k<T.
$$

For any mixture $w$, multiply by $w_k$ and sum. The right side bounds the sequential reward from above. The left side is at most $\sum_i u_i$ times the best single-look reward since each $\sum_k w_k A_{ki}$ is at most that optimum. This proves the factor without estimating the failure distribution.

The [solver](grid_bound.py) uses floating-point linear programming to suggest weights. The verifier recomputes hypergeometric powers as fractions, rounds each power down in the matrix and up on the right at resolution $10^{-10}$, and checks all inequalities by integer arithmetic using the [stored weights](grid_bound.json). Run with no arguments to verify and regenerate this table. Use --fit only to generate a separate candidate certificate. Neither the optimizer nor the rounding of its proposal is trusted for validity.
