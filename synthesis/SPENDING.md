# Spending rejection risk across adaptive reads

A policy may jump over a read based on earlier predictions. Suppose we know only its probability of rejecting by each prefix when the panel has exactly $T$ correct predictions. With free access to the grid, that curve suffices to build a rule that rejects failures at least as often by every deadline and protects every passing count. With paid reads this gives a ceiling. The replacement can inspect more prefixes than the original policy.

## A simultaneous comparison at every prefix

Fix $N$ bits with $k$ ones, a threshold $1\le T<N$ and a grid $0<n_1<\cdots<n_d<N$. Draw a uniform order independent of all policy coins. A policy can request later grid prefixes, reject at a requested prefix or finish the full panel. It uses only revealed bits, earlier actions and independent coins. Keep the policy fixed when varying $k$. Generate the entire latent order even after a jump, rejection or completion. Let $X_i$ count the ones in the first $n_i$ bits, $\tau$ be the index of the rejection ($\infty$ if none), and
$$
Q_{ki}=\Pr_k(\tau\le i).
$$

**Theorem.** For every such policy there is one policy inspecting the grid in order until rejection or final completion, with a lower count cutoff and at most one randomized boundary per look, satisfying simultaneously for every $i$
$$
Q^*_{Ti}=Q_{Ti},\qquad Q^*_{ki}\ge Q_{ki}\ (k<T),\qquad
Q^*_{ki}\le Q_{ki}\ (k>T).
$$
The cutoffs depend only on the grid, $T$ and the cumulative spending curve $Q_{Ti}$. The same construction works for any prescribed nondecreasing curve in $[0,1]$.

**Construction.** Put $Q_{T0}=0$. At look $i$ spend exactly $s_i=Q_{Ti}-Q_{T,i-1}$ of the original unit target mass on *new* rejections. The surviving target mass is $1-Q_{T,i-1}\ge s_i$. Reject the lowest surviving counts first and use a fresh uniform coin to split the last atom if needed. Fill gaps to make the conditional rejection probability nonincreasing in the count. Always reject below the target support
$I_i=[\max(0,T+n_i-N),\min(n_i,T)]$ and never newly reject above it. This convention applies even at zero spend or with no target survivors.

**Proof at the target.** Track the subprobability measure of all paths rejected by $i$, indexed by the *latent* count $X_i$. Write $D_i(t)=\Pr_T(\tau\le i,X_i\le t)$, $A_i(t)=\Pr_T(\tau<i,X_i\le t)$ and $P_i(t)=\Pr_T(X_i\le t)$. Use stars for the replacement. Initially $A_1=A_1^*=0$. The construction gives
$$
D_i^*(t)=\min\{P_i(t),A_i^*(t)+s_i\},\qquad
D_i(t)\le\min\{P_i(t),A_i(t)+s_i\}.
$$
Thus $A_i^*\ge A_i$ implies $D_i^*\ge D_i$ with equal total mass.

At any fixed $k$, the transition from $X_i=x$ to $X_{i+1}$ adds a uniform sample from the $N-n_i$ remaining bits with $k-x$ ones. It is independent of the earlier decisions given $x$. Increasing a feasible $x$ by one removes one remaining one. Using the same sampled positions, the next cumulative count increases by zero or one. The transition therefore preserves lower cumulative order of equal-mass measures, by integrating the decreasing conditional probability of a lower tail. Applying it at $T$ gives $A_{i+1}^*\ge A_{i+1}$ and proves the induction. Equal masses also give the reverse inequality on every upper tail.

**Transfer to other counts.** Conditional on $X_i=x$, the prefix is uniform over words with $x$ ones whenever that count is possible. On $I_i$, the stopped measure at $k$ therefore equals the one at $T$ multiplied by
$$
L_i^k(x)=\frac{\Pr_k(X_i=x)}{\Pr_T(X_i=x)}.
$$
On adjacent common support points the ratio $L_i^k(x+1)/L_i^k(x)$ is
$$
\frac{k-x}{T-x}\frac{N-T-n_i+x+1}{N-k-n_i+x+1}.
$$
For $k<T$ this is at most one, with zeros of $L$ at the right if present. For $k>T$ it is at least one, with zeros at the left if present. Disjoint supports give $L=0$ throughout $I_i$. By summation by parts, the target inequalities hold against every nonnegative decreasing weight for lower tails and in reverse against every nonnegative increasing weight for upper tails. Apply them to $L$ times the corresponding tail indicator.

For $k<T$, the only possible extra support lies below $I_i$, where the replacement has rejected every path by $i$. This proves lower-tail dominance on the whole count range. For $k>T$, **previous rejections can reach counts above $I_i$**. Induct on $i$ at this fixed $k$. At the first look the replacement makes no such rejections. If its stopped mass on every upper tail at $i-1$ was at most the original's, the increasing transition at $k$ preserves this inequality for inherited mass at $i$. Indeed every conditional upper-tail probability is a nonnegative increasing weight, even when the two masses differ. Above $I_i$ the replacement adds nothing and the original can only add mass. Combining this comparison with the weighted comparison on $I_i$ proves the induction for every upper tail. Taking whole tails proves the theorem.

Finally, coupling populations by turning zeros into ones in a common order and using common boundary coins makes $Q^*_{ki}$ nonincreasing in $k$. Hence $Q_{Td}\le\alpha$ suffices **after replacement**. It can fail for the original [jumping policy](../readcost/CAP.md).

## Optimizing the spending curve

Write $F_{ki}(a)$ for the replacement's $Q^*_{ki}$ given $0\le a_1\le\cdots\le a_d\le1$ at $T$. For every prefix it is **concave for $k<T$ and convex for $k>T$**, and $F_{Ti}(a)=a_i$. Indeed, draw between the rules for $a$ and $b$ before observation with probabilities $u,1-u$. The target curve is $ua+(1-u)b$. Applying the theorem to the draw gives
$$
F_{ki}(ua+(1-u)b)\ge uF_{ki}(a)+(1-u)F_{ki}(b)
$$
for $k<T$ and the reverse for $k>T$.

These functions are piecewise linear. A compact linear program uses the probability of a **particular word** $p_{ki}(x)=\binom{N-n_i}{k-x}/\binom Nk$, with impossible placements assigned zero. Over all length-$n_i$ words with count $x$, sum the coin probabilities of surviving to the look into $u_i(x)$ and newly rejecting there into $z_i(x)$. Treat early completion as never rejecting. The flows obey
$$
\begin{aligned}
u_1(x)&=\binom{n_1}{x},\qquad 0\le z_i(x)\le u_i(x),\\
u_{i+1}(y)&=\sum_x\binom{n_{i+1}-n_i}{y-x}\big(u_i(x)-z_i(x)\big),\\
Q_{ki}&=\sum_{j\le i}\sum_x p_{kj}(x)z_j(x).
\end{aligned}
$$
Each surviving word contributes once per extension. Conversely reject with probability $z_i(x)/u_i(x)$ at positive flow to realize these equations. Thus the attainable curves form a polytope. Fixing $Q_{Ti}=a_i$ for all $i$, the theorem identifies $F_{ki}$ with the upper or lower boundary of its projection onto the target curve and $Q_{ki}$. The same flows optimize linear objectives without discretizing spending.

## Exact free-observation optimum

Let $w_k\ge0$ sum to one. Rejection at $i$ earns $g_{ki}$, completion earns zero and $g_{k,d+1}=0$. Assume $g_{ki}$ is nonincreasing in $i$ for $k<T$ and nondecreasing for $k>T$, including the terminal zero. At $T$ allow any rewards. Examples include saved suffix work $N-n_i$ on failures and a fixed nonpositive miss penalty on passes. The expected reward at $k$ is
$$
\sum_{i=1}^d (g_{ki}-g_{k,i+1}) Q_{ki}.
$$
The theorem improves this expression weakly at every $k$. Thus maximizing the mixture subject to $Q_{kd}\le\alpha$ for all $k\ge T$ gives exactly the optimum under the single target constraint. One rule serves the mixture. Its optimum is bounded above by the weighted sum of separate per-count optima, which may choose different rules.

For $0\le\alpha\le1$ and $\lambda\ge0$ compute backwards
$$
\begin{aligned}
C_d(x)&=0,\\
C_i(x)&=\sum_y\binom{n_{i+1}-n_i}{y-x} V_{i+1}(y)\quad(i<d),\\
V_i(x)&=\max\left\{0,\ C_i(x),\ \sum_k w_k g_{ki}p_{ki}(x)-\lambda p_{Ti}(x)\right\}.
\end{aligned}
$$
Each extension ending at $y$ has the same suffix value, so the binomial factor counts words. Free intermediate observations can always be ignored. The penalty remains even when $w_T=0$. The optimum is
$$
H(\alpha)=\min_{\lambda\ge0}\left\{\lambda\alpha+\sum_x\binom{n_1}{x}V_1(x)\right\}.
$$
Indeed the recursion maximizes reward minus $\lambda Q_{Td}$. Independent randomization convexifies finitely many deterministic risk and reward pairs, so the one-constraint linear program gives this dual with equality. Any nonnegative multiplier gives an upper bound. One can achieve the optimum by mixing at most two deterministic lower-tail schedules. To see this, replace an optimal policy as above and freeze all its boundary coins. The resulting distribution is supported on deterministic lower-tail schedules. Optimizing over their finite hull needs at most two endpoints. A generic maximizing policy at a trial multiplier need not be feasible.

## A ceiling for paid jumps

Let $F$ be the direct full cost. Suppose **every** completion costs at least $m\in[0,F]$ and every rejection ending at $n_i$ costs at least $r_i\ge0$ in total, including all previous reads. For each fixed panel total these bounds must hold along every route, or for conditional means given the decision history and endpoint. Set
$$
\rho_i=\min\{m,r_i,r_{i+1},\ldots,r_d\},\qquad g_i=m-\rho_i.
$$
The suffix minimum is the greatest nondecreasing minorant of the rejection floors capped at $m$. For a failing $k$, use weight one at $k$ and rewards $g_i$ there in the free problem, writing its value as $H_k^{\rm free}$. Any paid policy meeting the risk budget has
$$
\mathbb E_k[F-\mathrm{cost}]\le F-m+H_k^{\rm free}(\alpha).
$$
Indeed the free observer can simulate the policy, ignoring skipped reads. Completion then saves at most $F-m$, and rejection at $i$ saves at most $F-m+g_i$. When $m=F$ there is no baseline credit. In the idealized free model with actual endpoint prices $r_i$ and completion price $m$, the envelope is exact for failure savings. After deciding to reject one can wait for the cheapest remaining endpoint, ignoring the intervening bits, or complete if that is cheaper. With paid reads the ceiling need not be attained. Even a strict [advantage of jumping](../readcost/SEPARATION.md) is consistent with it.

Under the fixed-path and recovery assumptions of [Proposition 3](THEORY.md), use $A=\sum_{\rm failures}(F-m+H_k^{\rm free})$ and $B=U+(L-S)F-A$. When $B\ge0$ the same accounting gives $\mathbb E Z/\mathbb E J\ge m+B/S$, provided later confirmations also cost at least $m$. This is a bound only. Measured single-look means alone do not certify the required price floors for adaptive routes.

## Two checks on the size of the ceiling

**Separate prefix powers.** For failing $k$, let $\pi_{ki}(\alpha)$ be the power of the randomized lower tail spending $\alpha$ at $n_i$ alone. The event $\tau\le i$ is a randomized test based on that prefix with risk at most $\alpha$ at $T$. The likelihood ratio above gives $Q_{ki}\le\pi_{ki}(\alpha)$. With $g_{d+1}=0$,
$$
H_k^{\rm free}(\alpha)\le\sum_i(g_i-g_{i+1})\pi_{ki}(\alpha).
$$
This cheaper ceiling allows incompatible rejection events. Take $N=4,T=2,k=1$, lengths $1,2$, rewards $3,2$ and $\alpha=1/6$. Separate powers $1/4,1/2$ give $5/4$. We may exhaust the target budget at the last look since failure rewards are nonnegative. With first spend $a\in[0,1/6]$, the construction gives first power $3a/2$. At look two the remaining spend $1/6-a$ fits entirely on surviving $00$ words, whose likelihood ratio is three. The resulting cumulative power is $1/2-3a/2$. The optimum is $1$ at $a=0$.

**A blind skip.** Allow a zero-cost, zero-observation rejection with probability $b$ before entering the grid. For $0\le\alpha<1$ its exact effect in the free failure model, measured against completion at $m$, is
$$
\max_{0\le b\le\alpha}
\left[bm+(1-b)H_k^{\rm free}\!\left(\frac{\alpha-b}{1-b}\right)\right].
$$
Conditioning on no skip gives the residual risk budget, and an independent coin attains the mixture. Since the value is nondecreasing in risk and at most $m$, adding this option improves the optimum by at most $\alpha(m-H_k^{\rm free}(\alpha))$. A blind skip alone saves at most $\alpha m$ against that completion. Spending the full budget blindly and again on the observed branch would generally violate the constraint.

## How much can extra free looks buy?

The numerical factor is a [bounded prophet inequality](FACTOR.md). We include an elementary proof to isolate which inequalities must be tight. The screening question is whether one finite-panel procedure can approach equality at all deadlines simultaneously. See also [the analysis of image-linear prices](LINEAR.md).

Fix $0<\alpha<1$ and a distribution $w$ supported on failing counts, possibly a point mass. Use **one common policy** for that distribution, with nonincreasing rewards $g_1\ge\cdots\ge g_d\ge g_{d+1}=0$ independent of the count. Work in the free model, with no zero-read rejection or completion surcharge. Let $H$ be its sequential optimum. Let
$$
\pi_i=\sum_{k<T}w_k\pi_{ki}(\alpha),\qquad G=\max_i g_i\pi_i .
$$
The same randomized lower tail maximizes every summand. Thus $G$ is the best **single look** with its own level constraint, including independent mixtures of such looks. A one-look menu sharing risk across lengths is a different comparator.

**Bound.** For $d\ge2$,
$$
G\le H\le G\big[1+(d-1)(1-\alpha^{1/(d-1)})\big]
\le G\big[1+\log(1/\alpha)\big].
$$
For $d=1$ equality holds at $G$. For the proof assume $g_1>0$, since otherwise all values vanish. A blind coin after the first read gives $G\ge\alpha g_1$. The separate prefix powers bound $H$ by $\sum_i(g_i-g_{i+1})\pi_i$. Split each $g_i=h_i+\ell_i-G$ with $h_i=\max(g_i,G)$ and $\ell_i=\min(g_i,G)$. For $i<d$, use $\pi_i\le G/h_i$ on the $h$ drop and $\pi_i\le1$ on the $\ell$ drop. Since $g_d\pi_d\le\ell_d$ and $\ell_1=G$,
$$
H\le G\sum_{i=1}^{d-1}(1-h_{i+1}/h_i)+G .
$$
The ratios have product $h_d/h_1\ge G/g_1\ge\alpha$. The arithmetic-geometric mean inequality gives the finite bound, and $1-x\le-\log x$ gives the logarithmic one. Alternatively the sum of separate powers is at most $\int_0^{g_1}\min(1,G/t)\,dt=G[1+\log(g_1/G)]$.

**Sharpness for a mixture and flexible prices.** Fix $d\ge2$, $\alpha$ and any limiting target prevalence $p\in(0,1)$. Put
$$
v_i=\alpha^{(d-i)/(d-1)},\quad g_i=\alpha/v_i,\quad
e_i=3^{i-d}/2,\quad n_i=\lfloor N^{e_i}\rfloor,\quad T=\lfloor pN\rfloor.
$$
For $j=2,\ldots,d$, give type $k_j=T-\lfloor N^{1-5e_j/12}\rfloor$ weight $(v_j-v_{j-1})/(1-\alpha)$. The weights sum to one and all counts are valid for large $N$. Write $\delta_j=(T-k_j)/N$.

Before look $j$, couple type $j$ and the target by changing $T-k_j$ ones to zeros in a common permutation. At look $i<j$ the probability of any difference is at most $n_i\delta_j=O(N^{-e_j/12})$ since $e_i\le e_j/3$. Any level-$\alpha$ test thus rejects that type with probability at most $\alpha+o(1)$. Giving power one to all types $j\le i$ shows $\pi_i\le v_i+o(1)$.

At each look $i\ge2$ reject if $X_i/n_i$ is below the midpoint of $T/N$ and $k_i/N$. The variance of the sampled fraction is at most $1/n_i$. By Chebyshev, both the target rejection probability and the probability of failing to reject type $i$ at this look alone are at most $\varepsilon_i=4/(n_i\delta_i^2)=o(1)$, since $n_i\delta_i^2$ grows as $N^{e_i/6}$. At look one reject blindly with probability $\alpha-\sum_{i=2}^d\varepsilon_i$, positive for large $N$. A union bound at $T$ and monotonicity give validity for every passing count. By look $i$, types $j\le i$ have been rejected with probability $1-o(1)$ and the rest with probability at least $\alpha-o(1)$. Thus one sequential rule attains cumulative powers $v_i+o(1)$ simultaneously.

It follows that $G\to\alpha$ and $H/G$ tends to
$$
\frac{\sum_i(g_i-g_{i+1})v_i}{\alpha}
=1+\sum_{i<d}(1-v_i/v_{i+1})
=1+(d-1)(1-\alpha^{1/(d-1)}).
$$
Taking $d$ large also approaches the logarithmic factor. The example uses prices $m=F=1$ and $r_i=1-g_i$. It does not show sharpness for one fixed failing count at arbitrary $d$, for linear image prices, or for paid adaptive reads.

**Corollary for a shared one-look budget.** Let $M$ optimize a single length drawn before observation, allowing its conditional level to vary subject to average risk $\alpha$. Even against this stronger comparator, the worst-case ratio $H/M$ grows with leading term $\log(1/\alpha)$ as $\alpha\downarrow0$. The upper bound follows from $M\ge G$.

For the lower bound take $\alpha<1/e$, $v=\alpha\log(1/\alpha)$, $v_0=\alpha$ and $v_i=v^{(d-i)/(d-1)}$ for $1\le i\le d$. Use $g_i=v/v_i$ and include type $1$ in the same weight formula. Run the midpoint test at every look and also spend $\alpha-\sum_{i=1}^d\varepsilon_i$ blindly at the first. The previous proof gives $G\to v$ and $H\to v[1+(d-1)(1-v^{1/(d-1)})]$. At conditional target risk $a$, coupling bounds the mixture power at look $i$ by $(v_i-\alpha)/(1-\alpha)+a+o(1)$ uniformly in $a$. Its gain is at most $v+a+o(1)$ since $(v_i-\alpha)/(1-\alpha)\le v_i$ and $g_i\le1$. Averaging gives $M\le v+\alpha+o(1)$. Thus
$$
\liminf_{d\to\infty}\liminf_{N\to\infty} H/M
\ \ge\ \frac{v}{v+\alpha}\,[1+\log(1/v)] .
$$
Divide by $\log(1/\alpha)$ and send $\alpha$ down to zero to obtain one. The order is first $N$, then $d$, then vanishing risk. This gives no finite-$d$ sharpness claim against the shared menu.
