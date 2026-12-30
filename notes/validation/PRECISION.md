# How much numerical precision does the reduction require?

[Claude's internal audit](REVIEW.md) correctly flagged that the margin applies only through the finite horizon $H$ and asked whether ordinary double precision preserves the signs. The [theorem statement](QUADRATIC.md) now specifies this horizon. The following test is a separate development check by Codex.

**Binary64 changed signs on larger constructed examples.** We also give a bounded fixed-point implementation with a sign guarantee. Both concern numerical simulation of the construction. Neither result measures a training speedup.

## A bounded representation for the evolving state

Use the exact rational update factor $r^j$ in each coordinate. After initialization and after each multiplication truncate toward zero to a multiple of $1/Q$, with

$$
Q=8(H+1)/\gamma_H.
$$

Here $\gamma_H$ is the [unrounded margin](QUADRATIC.md) and $1/\gamma_H$ is an integer. Compare the simulated state to exact evolution from the same chosen start, either the coefficient vector or its prescribed lattice truncation. Each step contracts previous coordinate error and adds less than $1/Q$ new error. Including the initial quantization, coordinate error at step $t$ is at most $(t+1)/Q$. With eight coordinates weighted by $1/4$, score error through $H$ is at most $2(H+1)/Q=\gamma_H/4$. Even the lattice start has margin at least $\gamma_H/2$, so no sign can change.

Store each coordinate as a signed integer of magnitude at most $Q$. Multiplication uses the exact numerator and denominator of $r^j$ before division toward zero. State and temporary integers each require $O(\log(H+1))$ bits as $j\le8$. In particular, the reduction does not require maintaining the exact rational trajectory's growing denominator. This bound does not assert that a hardware float with the same number of bits suffices.

## Stress test suggested in review

Use two edges, cover budget one, and $m$ vertices. The two edge sets are $\{(1,3),(1,4)\}$ and $\{(1,3),(2,4)\}$ with isolated vertices added. The construction gives $H=161+8m$. Pool the distinct admissible row patterns across both cases. There are 32 early patterns plus the terminal filler. Try both the exact and the lattice initializer on each, giving 66 deterministic simulations per horizon. Compare each sign to its prescribed value, including time zero.

[The diagnostic](precision.py) casts the step, diagonal and starting vector to Python binary64 floats and performs the update by multiplying the Hessian entry by the coordinate, multiplying by the step, and subtracting. It sums coordinates left to right. The fixed-point branch uses the equivalent exact contraction multiplier and truncates each resulting coordinate.

| Horizon | Binary64 traces with a changed sign / 66 | Changed decisions | Total decisions per implementation |
|---:|---:|---:|---:|
| 193 | 0 | 0 | 12,804 |
| 225 | 0 | 0 | 14,916 |
| 289 | 0 | 0 | 19,140 |
| 417 | 0 | 0 | 27,588 |
| 673 | 22 | 26 | 44,484 |
| 1,185 | 24 | 78 | 78,276 |
| 2,209 | 24 | 236 | 145,860 |
| 4,257 | 24 | 330 | 281,028 |
| 8,353 | 24 | 664 | 551,364 |

Fixed-point mismatches were zero in every row. At $H=673$, for a trace positive only at 1, 17 and 19, the float implementation starting from cast unrounded coefficients returned a positive score of about $1.91\times10^{-17}$ at time 18. The stipulated sign there is negative. Small perturbations and other arithmetic orders may give different floating-point results. The horizons were chosen for stress testing. The table gives neither a universal instability threshold nor independent estimates for natural workloads.

Reproduce with Python 3.10 or newer from the repository root. The recorded run used Python 3.12.4.

```sh
python3 -B notes/validation/precision.py
```
