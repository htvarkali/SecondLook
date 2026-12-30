# Trying a diagnostic without losing the timeout

This extension implements the [randomized fallback](../paper/safeguard.tex) for a fixed pair of restart rules. The original paper derived it after observing failures under shift. This code checks the arithmetic with synthetic attempts and can evaluate new paired logs. It does not change the original evaluation.

On **each fresh attempt**, independently choose timeout $A$ or diagnostic rule $B$ before initialization. A failed attempt incurs its full cost. The next one draws a new initialization and a new policy choice. A whole sequence ends on its first success.

## Inputs and scope

Call [summarize_fallback](fallback.py) with the two per-attempt cost arrays and two binary success arrays from the same ordered starts. For example, with the outputs from [decisions.py](decisions.py),

~~~python
from fallback import summarize_fallback

a, b = results["Fixed"], results["TimeRich"]
row = summarize_fallback(
    a["cost"], a["success"], b["cost"], b["success"],
    policy.t, policy.choices["Fixed"].cutoff, policy.choices["TimeRich"].cutoff,
    policy.h, seed,
)
~~~

The input costs are in updates. First hits at initialization, the checkpoint or a cutoff count. Timeout stops at the first hit or $C_A$. Only starts still unsolved at $t$ pay $h$ under $B$. The fee must already be included exactly once, even on a warning. A survivor either stops immediately or continues to a hit or $C_B$. The integer checkpoint satisfies $1\le t<\min(C_A,C_B)$, and $h\ge1$ can be fractional. Both rules must share the same uninterrupted training path for each start. Consistency checks reject incompatible records, but cannot detect every misalignment of rows.

Use one result per fixed rule pair, setting and initialization distribution. Keep timings separate. The guarantee concerns this update-cost model. Real device latency, setup work and changing fees fall outside it.

## Exact empirical value

Let $K_j$ and $s_j$ be the mean cost and success fraction for one attempt under rule $j$. Set

$$
\Gamma=\max\left\{\frac{t+h}{t+1},\frac{C_B+h}{C_A}\right\},
\qquad w=\frac{0.25}{\Gamma},
\qquad \Pr(B)=\frac{w}{1+w}.
$$

The expected work to a first success under independent resampling from the logged starts is

$$
R_{\rm mix}=\frac{K_A+wK_B}{s_A+ws_B}.
$$

Averaging the two rules' separate costs per solution with the attempt probabilities would assign the wrong weights when their success rates differ. The script checks the proof's inequality on each pair and checks $R_{\rm mix}/R_A\le 1.25$ when $s_A>0$ and some start has positive cost. This caps expected overhead. It gives no upper bound on the cost of a particular sequence.

| Empirical condition | Interpretation |
|---|---|
| $s_A>0$, $s_B=0$ | The mixture retains a positive solve rate. Trying $B$ adds cost. |
| $s_A=0$, $s_B>0$ | The mixture can solve, but the timeout ratio is undefined. |
| $s_A=s_B=0$ | The empirical resampling law cannot solve. No finite cost per solution is reported. |
| Every hit is at initialization | Both costs are zero. A relative cost is undefined. |

Undefined values use floating-point NaN. The flag `bound_applicable` is zero when the timeout comparison is undefined. A sample with zero hits does not establish zero population probability.

## Simulation and independent checks

The simulation resamples 100,000 rows uniformly with replacement, drawing an independent policy coin for each attempt. It divides the **total work of all simulated attempts** by their success count. This includes unsuccessful work even after the last success. It is a finite-sample ratio estimate of renewal cost, distinct from the mean of a fixed number of completed sequences.

The `mc_se` field is an approximate Monte Carlo standard error in updates per solution. With single-attempt work $K$, success indicator $S$ and $N=100{,}000$, the delta method gives

$$
\operatorname{SE}\approx
\frac{\sqrt{\mathbb E[(K-R_{\rm mix}S)^2]/N}}{\mathbb E S}.
$$

The moments use the exact empirical mixture. The simulated ratio and its standard error divide by the exact empirical timeout cost per solution. Rare successes can make the approximation unreliable. A simulated ratio can exceed 1.25 due to sampling noise. This check measures simulation noise only. It supplies no confidence interval for new training starts.

Run the [synthetic checks](test_fallback.py) from the repository root.

~~~sh
PYTHONPATH=extensions python3 -m unittest discover -s extensions -p 'test_fallback.py' -v
~~~

Two adversarial constructions check sharpness. With $(t,C_A,C_B,h)=(4,20,6,7)$, all starts hit at five and $B$ always warns. The ratio is exactly $1.25$. With $(4,6,18,2)$, one of $n$ starts hits at five and only that start triggers a warning. The others miss both cutoffs. The exact ratio $1+(3/40)(20n-14)/(6n-1)$ approaches $1.25$ from below. The tests also enumerate small cutoff grids and cover early hits, no-information rules, informative warnings, invalid records and zero-solve samples.
