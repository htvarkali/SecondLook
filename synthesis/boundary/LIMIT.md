# The all-length limit for adaptive screens

**Theorem.** Let $0<\alpha<1$, $T/N\to p\in(0,1)$, $s_N=\sqrt{Np(1-p)}$ and $(T-k)/s_N\to D>0$. Use [uniform panels](../PANELS.md) with failure share one at $k$. Let $A_N$ be the supremum of expected reward divided by expected visits under failure. Each visit reveals the ordered correctness bits up to a chosen length, without item identities. Rejection earns the remaining fraction on failure. Completing earns zero. The probability of rejection must be at most $\alpha$ for every $K\ge T$.

Define $A_\alpha(D)$ by the same problem in the [Gaussian experiment](UPPER.md). A visit at $0<f<1$ reveals Brownian motion $W$ with constant drift $\theta$ through time $t=f/(1-f)$. The failure drift is $D$. Require the cap at **every** drift $\theta\le0$. Then
$$
A_N\longrightarrow A_\alpha(D).
$$
In both problems visits strictly increase, starting at a fixed positive length or fraction. Each next visit is chosen using only information already purchased and independent coins. No observation between paid visits may trigger a new visit. Randomizing the first length subject to a separate cap at each choice cannot improve the supremum, since the ratio of averages is bounded by the best conditional ratio. It suffices to use bounded numbers of visits with arbitrary bounds. For finite expected visits on failure, truncating by completing after a fixed number converges in reward and cost and never increases risk. Infinite mean gives no positive price.

## Rounding the visits

Fix an integer $J\ge2$. Keep the fractions $j/J$ for $1\le j<J$, using $\lfloor Nj/J\rfloor/N$ on panels with $N\ge J$. The maximum spacing including endpoints is at most $\Delta=1/J+1/N$, with the second term zero in the Gaussian problem.

Round each request up to the next available point, retaining exact grid requests. At that point simulate the original policy, disclosing internally only the prefix it requests. Further requests within the purchased prefix need no new visit. A request beyond the last point forces completion. If even the first request lies there, the original ratio is at most $\Delta$. Otherwise the rounded rule earns at most $\Delta$ less on any failure path, never pays more visits and never adds a rejection. Its first visit is fixed. Thus restricting the supremum to the grid loses at most $\Delta$, since every denominator is at least one. At grid visits, observing just the new endpoint suffices. Conditional on endpoints, the internal orders in successive blocks are independent uniform permutations, or independent Brownian bridges in information time. Neither simulation requires the unknown parameter.

## Comparing the two fixed grids

Write $l_i$ for the lengths of the $J$ successive panel blocks, including the last block up to $N$. Put $a_i=l_i/N$, $a=1/J$, and let $B_i$ be the number correct in block $i$. For $i<J$ set
$$
Y_i=(a_iT-B_i)/s_N,\qquad \theta_N=(T-K)/s_N.
$$
The continuous counterparts are increments over the fraction grid of $(1-f)W(f/(1-f))$, a Gaussian bridge with mean $\theta f$ and covariance $\min(f,h)-fh$ at fractions $f,h$. The vector of its first $J-1$ increments has means $a\theta$ and covariance entries $a\mathbf 1\{i=j\}-a^2$.

Independently add uniform noise on $[-1/(2s_N),1/(2s_N)]$ to each $Y_i$. The joint law of this vector converges in total variation to the Gaussian increment law at $\theta_N$, uniformly for bounded $|\theta_N|$. Here is a direct density proof. Put $r=K/N$ and $v_i=(B_i-l_i r)/s_N$ for all $J$ blocks. Then $v_i=a_i\theta_N-Y_i$ for $i<J$ and $v_J=-\sum_{i<J} v_i$. On bounded sets of $v$, the joint probability of the first $J-1$ counts is
$$
\frac{\prod_{i=1}^J\binom{l_i}{B_i}}{\binom NK}
=\frac{s_N^{1-J}(1+o(1))}{(2\pi)^{(J-1)/2}\sqrt{\prod_i a_i}}
\exp\left(-\frac12\sum_{i=1}^J\frac{v_i^2}{a_i}\right).
$$
Indeed $r\to p$ uniformly, all $a_i\to a>0$, and the linear terms in the Stirling expansion cancel since $\sum_i v_i=0$. The quadratic coefficient uses $s_N^2/[Nr(1-r)]\to1$ and the cubic remainder is $O(N^{-1/2})$. Dividing by cell volume $s_N^{1-J}$ gives uniform convergence on compact sets to the stated normal density evaluated at the corresponding drift. Its determinant is $a^J$ and its quadratic form includes the last squared deviation. Bounded second moments control the tails. This proves the assertion.

The noise can be added online as blocks become available. Conversely, round each Gaussian increment to the corresponding lattice to recover a simulated count, completing if a block count lies outside its physical range from zero to the block size. This simulation does not use the unknown total. Rounding inverts the noise almost surely, so total variation contracts in this direction as well. On a jump, first generate any skipped grid endpoints using the parameter-free bridges. Thus either simulation is causal. Variation bounds on the full vector hold for all policies, even ones varying with $N$, since applying the same randomized decisions cannot increase total variation.

## Keeping every passing constraint

At bounded drifts, a panel policy transferred to the Gaussian grid has rejection probability at most $\alpha+o(1)$ for all passing drifts in a fixed compact interval. Indeed each such drift is within $1/s_N$ of a passing lattice drift, and translating the normal density by this much changes its law by $o(1)$ in total variation. Transferring in the reverse direction uses the Gaussian cap directly at the lattice drifts. Failure rewards and expected visits agree up to $o(1)$ before clipping, since visits are bounded by $J-1$, fractions differ by at most $1/N$, and the failure drifts converge.

In the receiving experiment, complete at the first visit if the actual cumulative bridge value there is below $-M$. Use $\sum_{i\le j}Y_i$ on panels. This removes rejections and visits. Its loss of failure reward is $O(M^{-2})$ uniformly for large $N$. Indeed the first mean is the drift times the observed fraction, and the variance is bounded uniformly even at extreme passing totals, by the hypergeometric variance formula or its Gaussian counterpart. The first fraction is at least $1/(2J)$ for large $N$. For drifts below $-4JM$, reaching $-M$ therefore has probability $O(M^{-2})$, less than $\alpha$ for sufficiently large fixed $M$. Use the compact comparison on $[-4JM,0]$. If the resulting uniform risk bound is $\alpha+\epsilon_N$ with $\epsilon_N\to0$ nonnegative, retain each terminal rejection with independent probability $\alpha/(\alpha+\epsilon_N)$ and complete otherwise. This restores the exact cap, changing reward by $o(1)$ without changing visits.

For each grid the two suprema consequently agree in the limit, taking $N\to\infty$ before $M\to\infty$. Now let $J\to\infty$ in the rounding bounds. $\square$

**Continuity.** In information units $u=D^2t$, the process $D W(u/D^2)$ has unit failure drift and the same set of nonpositive passing drifts for every $D>0$. The admissible policies coincide in these units. Only the reward $D^2/(D^2+u)$ changes. It increases with $D$ and varies continuously in $D$ uniformly over $u\ge0$ near each positive $D$. Hence $A_\alpha(D)$ is nondecreasing and continuous there.
