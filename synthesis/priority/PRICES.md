# A finite upper bound that does not use timing

The [comparison](price_limits.py) is a post hoc analysis of the distribution that gives equal weight to each full-arm checkpoint through first hit or budget. It asks whether the **single** ranked look selected on development could pay more per read than a uniform rule allowed to adapt without a stage limit on the same eleven lengths. No elapsed costs, forecast or optimization on evaluation outcomes enter the ranked rule.

## Comparator

A uniform rule sees only the sampled correctness bits of one uniformly ordered panel. It has no identities or side information from other checks, earlier models or update number. It can use private coins. The first length is fixed or randomized subject to a separate cap for each choice. Every passing count has rejection probability at most 0.01. Each observed prefix costs one visit. Rejection on a failing panel earns the unseen fraction. A mistake earns nothing.

Let $s_i$ be the maximum unconditional probability of correct rejection at length $i$ alone. This includes the failure share. As in [the panel proof](../PANELS.md), a randomized tail test at the boundary passing count simultaneously maximizes rejection on every failing total. Its cap is exact, and $s_i$ is nondecreasing.

## Relaxation

Let $i$ be the first index, $u$ the ultimate probability of a correct rejection, and $Q_k$ the probability of a correct rejection by index $k$. Simulating all decisions up to $k$ on the purchased prefix gives $Q_k\le\min(s_k,u)$. Since the reward $g_k$ decreases, the highest possible gross reward under these inequalities is obtained by saturating them. Any correct stop after the first read requires at least one more payment, so mean visits are at least $1+(u-s_i)_+$. The resulting ratio is linear fractional between successive caps, hence maximized at an endpoint. For $u\le s_i$ the best endpoint is $s_i$. The adaptive price is therefore at most

$$
\max_{i\le j}\frac{g_i s_i+\sum_{\ell=i+1}^j g_\ell(s_\ell-s_{\ell-1})}{1+s_j-s_i}.
$$

Averaging over first choices preserves this upper bound. It is a relaxation because a single policy may be unable to attain every cumulative cap, and more than two visits may be required.

## Integer implementation

For uniform looks the calculation fills the upper error tail, randomizing on the next atom to use the whole cap. The ranked one-look calculation uses the actual frozen deterministic boundary after subtracting its group and observed errors. The entire group is charged. Exact integer binomial counts give the atom and tail probabilities, with a separate check bracketing each cap. Only the final probability of correct rejection per panel is rounded down in units of $10^{-10}$. Increasing each mean cap by one such unit relaxes both inequalities at fixed $u$, so it preserves an upper bound. All remaining optimizations use rational arithmetic. The [output](frontier.json) reports integer units at that scale.

Even a strict separation here concerns the value of information in this particular empirical law. It would not prove a speedup, remove the cost of learning the ranking, establish a population result or compare to a uniform screen with extra covariates. An overlap between the ranked price and the relaxed uniform range is inconclusive.

## All integer lengths

Partition lengths 1 through 12,288 into bins of 64. Credit any correct stop in a bin with the unseen fraction at its **left** endpoint. Bound cumulative correct mass by the randomized power attainable at its **right** endpoint. The final bin receives full knowledge of failure. These two relaxations can only increase the bound. A policy with its first look in bin $i$ must still pay for at least one further look on each path rejecting in a later bin. Several visits in one bin may conservatively be treated as a single charge. The same vertex calculation now covers every choice of lengths, including more than one observation per bin. No regularity of power between grid points is needed.

For each right endpoint the checker obtains the randomized boundary once, then adds errors one at a time, holding the test fixed. If $A_k$ placements have at least $x$ sampled errors and $B_k$ have exactly $x-1$, then

$$
A_{k+1}=[(M-k)A_k+(n-x+1)B_k]/(k+1),\qquad
B_{k+1}=B_k(M-n-k+x-1)/(k+2-x).
$$

The first identity counts every new placement once per possible added error. The second follows from the ratio of consecutive binomial coefficients for the unsampled part. Small cases are checked against direct integer tails, including the boundary atom. This proof enlarges the uniform comparison class without modifying the single ranked policy or any recorded timing contrast.
