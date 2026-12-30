# An exact frontier for a common sequential screen

How many validation images can a screen save if it must use the same rule on every checkpoint? The answer below optimizes an empirical distribution of failing counts. It applies to one checkpoint at a time and requires no independence across checkpoints. The objective gives no credit for skipping any part of a passing check.

## Model and result

There are $N$ binary correctness indicators with fixed total $K$. A uniformly random order, independent of the indicators, reveals the bits in batches. Fix integer looks $0=n_0<n_1<\dots<n_L=N$, a passing threshold $1\le T\le N$ and a risk budget $0<\alpha<1$. Write $X_i$ for the count in the first $n_i$ bits. At a permitted look $i<L$ the screen can reject the checkpoint or continue. Reaching $N$ always means full verification. For a mandatory first batch, disable rejection at $i=0$.

A rule may use the bits observed so far and independent randomness. It has no access to example identities, scores, previous checkpoints or the true $K$. Let $\tau$ be the rejection index, with $\tau=L$ for full verification. Let $A$ be any probability distribution on $\{0,\ldots,T-1\}$. For example, give each retained subthreshold development check equal weight, including repetitions. If there are no such checks, this empirical objective is undefined.

**Theorem.** Among all rules satisfying

$$
\Pr_k(\tau<L)\le\alpha \qquad \text{for every } k=T,\ldots,N,
$$

the maximum of $\mathbb E_A[N-n_\tau]$ is unchanged if the constraint is imposed only at $k=T$. An optimum draws one of at most two deterministic schedules before seeing any bits. Each schedule rejects at its first permitted look with $X_i\le c_i$, with a possibly different integer cutoff at every look. A cutoff of $-1$ disables rejection. The **mixture** satisfies the risk budget. The more aggressive component alone can exceed it.

## Linear program and dual

Let $p_i^k(x)=\Pr_k(X_i=x)$ be the hypergeometric mass and $a_i=\sum_k A(k)p_i^k$. The backward bridge

$$
B_i(x,y)=\Pr(X_i=x\mid X_{i+1}=y)
=\frac{\binom{n_i}{x}\binom{n_{i+1}-n_i}{y-x}}{\binom{n_{i+1}}{y}}
$$

is independent of $K$ whenever the conditioning event has positive probability. Impossible binomial coefficients are zero. Keep states $0\le x\le n_i$ for the following formulation.

Define $h_i(x)$ and $z_i(x)$ as the probabilities of reaching look $i$ and rejecting there, respectively, **conditional only on** $X_i=x$. These probabilities average over all equally likely ordered prefixes with that count and over any rule randomness. Thus the same arrays apply for all $K$. The exact feasible flows satisfy

$$
h_0(0)=1,\qquad 0\le z_i\le h_i,\qquad
h_{i+1}=B_i^\top(h_i-z_i),\quad i<L.
$$

Set $z_i=0$ at disabled looks. Given the later count and the earlier count, the order of earlier bits is uniform. This proves the flow equation even for history-dependent rules. Conversely, on reaching $(i,x)$, reject with probability $z_i(x)/h_i(x)$ if $h_i(x)>0$, and continue otherwise. Induction gives precisely the prescribed flows.

Maximize $\sum_{i<L}(N-n_i)a_i^\top z_i$ subject to the flows and $\sum_{i<L}(p_i^k)^\top z_i\le\alpha$ for every $k\ge T$. For the relaxation retaining only $k=T$, ordinary finite linear programming duality gives the value

$$
\min_{\lambda\ge0}\bigl\{\lambda\alpha+V_0(0)\bigr\},\qquad
V_L=0,\qquad
V_i=\max\bigl\{(N-n_i)a_i-\lambda p_i^T,\ B_iV_{i+1}\bigr\}.
$$

Use the second argument alone at disabled looks. The maximum is componentwise. Indeed, for a unit of conditional flow, rejecting takes the first reward and continuing earns the bridge-weighted future value. This recursion divides by no probabilities, so it also handles disjoint supports. Any nonnegative price gives an upper bound. A minimizing price is needed for exact optimality.

## Why a single risk constraint suffices

**1. Enlarge the mixture temporarily.** Replace $A$ in the objective by $A_\varepsilon=(1-\varepsilon)A+\varepsilon\delta_T$ for $0<\varepsilon<1$. This is a proof device. Denote its masses by $a_i^\varepsilon$. They are positive wherever $p_i^T$ is positive, including at the terminal look. All calculations below use states in the support of $A_\varepsilon$.

**2. Compare the two actions.** Fix $\lambda\ge0$. Maximizing penalized expected savings is equivalent to minimizing expected images used under $A_\varepsilon$ plus $\lambda\Pr_T(\tau<L)$. On a prefix with count $x$, the conditional price for rejecting is

$$
d_i(x)=\lambda\,p_i^T(x)/a_i^\varepsilon(x).
$$

The count ratio is also the likelihood ratio of the entire ordered prefix because all its arrangements are equiprobable given the count. Consequently $d_i(X_i)$ is a martingale under $A_\varepsilon$, including at $L$. The conditional law of the next count depends only on the current count. With $\Delta_i=n_{i+1}-n_i$ and remaining optimal cost $C_i$, the recursion is

$$
C_L=0,\qquad
C_i(x)=\min\{d_i(x),\ \Delta_i+\mathbb E_\varepsilon[C_{i+1}(X_{i+1})\mid X_i=x]\}.
$$

At a disabled look take the continuation cost. Subtracting from the martingale gives $U_L=d_L$ and

$$
G_i(x)=\mathbb E_\varepsilon[U_{i+1}(X_{i+1})\mid X_i=x]-\Delta_i,
\qquad U_i=d_i-C_i=\max\{0,G_i\}.
$$

At a disabled look $U_i=G_i$. At a permitted look rejecting is strictly better for $G_i<0$ and tied at zero.

**3. Show monotonicity.** For a given $n_i$, the support of $p_i^k$ is the integer interval $[\max(0,n_i+k-N),\min(n_i,k)]$. Both endpoints increase weakly with $k$. Within the common support, the ratio of adjacent masses

$$
\frac{p_i^k(x+1)}{p_i^k(x)}
=\frac{(k-x)(n_i-x)}{(x+1)(N-k-n_i+x+1)}
$$

increases with $k$. Together these facts give monotone likelihood ratios, including at the support edges. Thus $d_i(x)$ increases weakly with $x$, since $T$ is the largest count in $A_\varepsilon$. They also imply that the posterior distribution of $K$ shifts stochastically upward with $x$. For two attainable counts $x<x'$, the posterior masses at $k<k'$ obey the cross-product inequality favoring $(x,k)$ and $(x',k')$. Summing over $k$ below and $k'$ above any cut gives the stochastic order even when some masses vanish.

The next count is stochastically increasing with the current count. To see this, couple the two posterior draws so that $k'\ge k$. The remaining populations have the same size, with success totals $k-x$ and $k'-x'$. Arrange their success sets to be nested and sample the same subset of $\Delta_i$ positions. The second draw can lose at most $x'-x$ successes relative to the first, exactly the difference already available in the current counts. Hence the second next count is at least the first.

Backward induction from $U_L$ now makes each $G_i$ and $U_i$ nondecreasing on its support. Both the strict and the weak rejection sets are lower tails. Extend them to integer cutoffs using the largest rejecting support point, or $-1$ if empty. Values in support gaps and above the support can be filled this way without changing either the perturbed objective or the risk at $T$.

**4. Choose the randomization.** The dual objective is the maximum of finitely many affine functions of $\lambda$, one per deterministic rule, each with slope $\alpha-\Pr_T(\tau<L)$. It has a finite minimizer since always verifying gives a lower bound $\lambda\alpha$. At zero price every optimum for the perturbed objective rejects at the earliest permitted look with probability one under $T$, because $A_\varepsilon$ includes $T$. Thus the minimizer is positive whenever a rejection look exists. If none exists, full verification is the only policy.

At a positive minimizer the active slopes bracket zero. Among active rules, continuing on every tie gives the lowest rejection probability under $T$, and rejecting on every tie gives the highest. Indeed, any optimal rule must take an optimal action at every reached history of positive probability under $T$. Along any such path, the first weak rejection precedes or equals its rejection, which precedes or equals the first strict rejection. Write the two risks as $r_-\le\alpha\le r_+$. If distinct, choose the aggressive rule with probability $(\alpha-r_-)/(r_+-r_-)$. If equal, either rule suffices. This attains the dual value at risk $\alpha$.

For each deterministic threshold schedule, the rejection event is decreasing in the bit vector. Couple all population totals by turning additional zeros into ones using one uniform permutation of positions. Rejection probability is therefore nonincreasing with $K$. The mixture obeys every passing-count constraint.

**5. Remove the perturbation.** For every rule the change in the objective is at most $\varepsilon N$. The set of mixtures of at most two deterministic threshold schedules is compact because there are finitely many schedule pairs and each mixing weight lies in $[0,1]$. As $\varepsilon$ decreases to zero, take a convergent subsequence of the constructed optima. Risk constraints are closed, and uniform convergence of objectives makes the limit optimal for the original single-constraint problem. Its full feasibility proves the theorem.

## Scope

This solves a common rule for a specified failure distribution. A bound that optimizes separately for each failing count allows more information and can be looser. The argument makes no claim of originality or wall-clock improvement. It omits launch and synchronization cost, missed-hit recovery, and the choice of when to begin monitoring. A deployed randomized rule needs a verified risk calculation for its actual cutoffs and mixing probability. Finite-precision optimization alone supplies no such guarantee.
