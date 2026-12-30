# Sharing a rejection budget across validation lengths

A screen can spend more than its nominal error budget on a length it rarely selects. How much can that buy? For a single uniform prefix the exact answer comes from mixing at most two deterministic decisions. With no completion overhead the sharp upper bound on the gain relative to separate budgets is a factor of $2-\alpha$. We also bound time per verified hit when a missed hit can change the rest of the run.

## Which error probability is controlled?

Fix $N$ correctness bits with $K$ ones and passing target $1\le T<N$. A menu chooses direct full validation or a length $n$ from a finite grid of positive proper prefixes. The draw precedes observation. Conditional on the choice and the past, sample in fresh uniform order. Use only the count $X_n$ and independent coins to reject or complete. Direct validation costs $F$. Total costs after choosing $n$ are $R_n$ on rejection and $C_n$ on completion. Prices are nonnegative and additive.

For each past, hold the entire menu fixed and require

$$
\Pr_k(\text{reject})\le\alpha\qquad (T\le k\le N),\qquad 0<\alpha<1.
$$

This averages over the length draw, including any probability of direct validation. The [earlier bound](../plaincheck/ENVELOPE.md) requires the inequality separately at every selected length. For a ceiling we let an oracle choose a menu knowing $K$. Even a menu chosen only on failures must pass every hypothetical null check with its selection probabilities and tests unchanged. Allowing the oracle to redesign the menu when testing its validity would make the constraint vacuous.

## Exact gain at a failing check

For $K<T$ put $P_k(n,b)=\Pr_k(X_n\le b)$ under hypergeometric sampling. Form a finite set $\mathcal V_K$ containing $(0,0)$ for direct validation and the following points for each $n$ and $b=-1,0,\ldots,n$.

$$
(a,g)=\left(P_T(n,b),\ F-C_n+(C_n-R_n)P_K(n,b)\right).
$$

Here $a$ is rejection risk at the target, $g$ is expected saving against direct validation, and $b=-1$ always completes. Keep only $b=-1$ when $R_n\ge C_n$.

**Proposition 1.** The maximum expected saving is
$$
H_K(\alpha)=\max_{(a,g)\in\operatorname{conv}(\mathcal V_K),\ a\le\alpha}g.
$$

**Proof.** At any chosen length let $p_k(x)=\Pr_k(X_n=x)$. On adjacent common support points the ratio $p_K(x)/p_T(x)$ changes by the factor
$$
\frac{K-x}{T-x}\frac{N-T-n+x+1}{N-K-n+x+1}\le 1.
$$
Thus at fixed target risk, transferring rejection probability toward lower counts while preserving rejected target mass weakly increases failure power. Counts possible only under $K$ precede the target support and cost no target risk. Counts possible only under $T$ exceed the failure support. If the supports are disjoint, a cutoff between them already has power one and target risk zero. The resulting lower tail with one randomized boundary mixes adjacent cutoffs. For $R_n\ge C_n$, always completing weakly improves both cost and risk. Finally, changing zeros into ones in a shared random order cannot increase the rejection probability of any lower tail. This includes the constant rules. Every mixture therefore has its largest passing risk at $T$. These replacements prove the upper bound and the mixtures attain it.

An optimum occurs at a vertex or where an edge crosses $a=\alpha$. With endpoints $a_L<\alpha<a_H$, choose the higher-risk endpoint with probability $(\alpha-a_L)/(a_H-a_L)$. A check on any proposed solution of value $v$ is a slope $\lambda\ge0$ satisfying $g\le v+\lambda(a-\alpha)$ for every point. Averaging this inequality proves optimality given feasibility. As in the [adaptive read problem](../readcost/CAP.md), one budget permits a two-policy mixture. Here the lower-tail argument handles every passing count without a cap.

## How large can the difference be?

Write $G=G_K(\alpha)$ for the best gain with separate level control at each length, including the option of direct validation. Let $D=\max_n(C_n-F)_+$, where $x_+=\max(x,0)$.

**Proposition 2.** For every failing count,
$$
G\le H_K(\alpha)\le (2-\alpha)G+(1-\alpha)D.
$$

**Proof.** Each point with $a\le\alpha$ earns at most $G$. For $a>\alpha$, use its test with probability $\alpha/a$ and otherwise complete at the **same length**. This is separately valid, so $G\ge(\alpha/a)g-(1-\alpha/a)D$. Consequently
$$
g\le G+(a/\alpha-1)_+(G+D)\le G+a(1/\alpha-1)(G+D).
$$
Average over a feasible mixture and use its mean risk bound.

**Sharpness with ordinary target prevalence and a cap.** Fix $\alpha\le\beta\le1$ and additionally require the test at each selected length to have passing risk at most $\beta$ after averaging its own coins. Its gain $g$ at risk $a$ obeys the same dilution inequality, now on $[0,\beta]$. Bounding the positive part by the chord through the endpoints gives
$$
H_{K,\beta}(\alpha)\le (2-\alpha/\beta)G+(1-\alpha/\beta)D.
$$
This bound also concerns a particular menu. Never average the budgets of different checkpoints.

Use exactly the two specified lengths and direct validation in each of the following sharpness examples. Here is a matching sequence for $D=0$ that works even at fixed limiting prevalence $p\in(0,1)$. Put $T=\lfloor pN\rfloor$, $K=T-\lfloor N^{3/4}\rfloor$, $n=\lfloor N^{1/8}\rfloor$, $\ell=N-\lfloor\alpha N\rfloor$, $F=C=N$, and $R_j=j$. Coupling the two short samples gives total variation at most $n(T-K)/N=o(1)$, so the short separately valid gain is at most $(\alpha+o(1))N$. For the long prefix, reject below the midpoint of the two count means. Their gap has order $N^{3/4}$ and both variances are at most $N$. Chebyshev's inequality gives passing risk $b\to0$ and power approaching one. Thus $G/N\to\alpha$.

On the short prefix reject with probability $\beta$ unless every bit is correct. Its risk $a$ and power both approach $\beta$ because the all-correct probability is at most $(T/N)^n$. For $\beta>\alpha$, choose this length with probability $(\alpha-b)/(a-b)$ for sufficiently large $N$ and the long rule otherwise. The risk is exactly $\alpha$, and the limiting gain divided by $N$ is $\alpha+(1-\alpha/\beta)\alpha$. The endpoints follow by taking $\beta=1$ or by observing that $\beta=\alpha$ is separate control. The short rule is nearly blind in this example. Its performance as a worst case does not imply that it is useful on training data.

**Finite check.** With the same prices, $N=16,T=2,K=0$ and lengths 13 and 14, rejecting on zero correct has respective risks $3/120$ and $1/120$, with gains 3 and 2. At $\alpha=1/100$ the best separate gains are $3(120/300)=6/5$ and 2. Choosing 13 one tenth of the time earns $21/10$. The line $g=3/2+60a$ bounds all points and certifies the mixture.

Completion overhead can preclude any finite multiplicative bound. Take $N=4,T=3,K=2,n=1$, $F=4,C_1=6,R_1=1$ and $\alpha=1/100$. Separate control gives power at most $1/50$, so direct validation wins and $G=0$. Choosing unconditional rejection after one bit with probability $1/100$ and direct validation otherwise earns $3/100$.

The coefficient of $D$ is also sharp. Fix $T=1,K=0,n=1,F=N,R_1=1$ and let $N$ grow. The best separate test rejects on zero with probability $p=\alpha N/(N-1)<1$. Set $C_1=N+D$ with $D=p(N-1)/(1-p)$, making its gain zero. Instead, draw one bit with probability $p$ and choose direct validation otherwise. Always reject on an observed zero. This earns $p(N-1)$ at target risk $\alpha$. Hence $H_K(\alpha)/D\ge1-p\to1-\alpha$.

For the capped version take $q=\min(1,\beta N/(N-1))$. Select the prefix with probability $p/q$, reject a zero with probability $q$ and use direct validation when the prefix is not selected. Its conditional risk is at most $\beta$ and total risk is $\alpha$. The gain equals $(p/q)[q(N-1)-(1-q)D]=D(1-p/q)$. For fixed $\beta<1$ this exactly attains the coefficient $1-\alpha/\beta$ for all sufficiently large $N$.

The dilution argument is related to standard bounds for concave envelopes. See the [comparison with existing results](PRIOR.md). The sharp examples are specific to the finite-panel model.

**Joint equality in a finite example.** Prescribe $G,D\ge0$ and $\alpha\le\beta<1$. Take $K=0$, $T=2$, lengths $1,N-1$ and $a=(N-2)/N>\beta$. Put $F=1+(G+D)a/\alpha-D$, $C_1=C_{N-1}=F+D$, $R_1=1$ and $R_{N-1}=F-G$. At the long length a zero count distinguishes failure for free in risk and earns $G$. At the short length reject a zero with probability $q$. Its gain is $-D+(G+D)aq/\alpha$ at target risk $aq$, so its separate optimum is also $G$. Draw the short length with probability $\alpha/\beta$ and set $q=\beta/a$. Use the long rule otherwise. The gain is exactly $(2-\alpha/\beta)G+(1-\alpha/\beta)D$. When $\beta=1$ choose conditional risk $a$ in place of $\beta$ and let $N$ grow.

## What if a true hit is missed?

Fix reference paths through the first hit or horizon. Across starts let $L$ count all reference checks, $S>0$ count first hits and $W>0$ be total reference cost. Use common prices and hold the residual $U=W-LF$ fixed. Each start must follow the same training and check grid up to its first hit or horizon, with no early abandonment. Only full confirmation can certify success. Each start contributes at most one hit. A miss can lead to arbitrary nonnegative further costs within the horizon, with any later confirmation costing at least $m=\min(F,\min_n C_n)$.

Set
$$
A=\sum_{i\,\text{failing}} H_{K_i}(\alpha),\qquad
B=U+(L-S)F-A,\qquad r=\min_n R_n.
$$
Let $Z$ be total cost, $J$ verified hits and $M$ missed first hits, counting a miss even if later recovered. Then $S-M\le J\le S$ and $\mathbb E M\le\alpha S$.

**Proposition 3.** If $B\ge0$, the least possible cost per verified hit in the oracle class satisfies
$$
\frac{\mathbb E Z}{\mathbb E J}\ge m+\frac{B}{S},
\qquad
1-\frac{\mathbb E Z/\mathbb E J}{W/S}
\le \frac{A+S(F-m)}{W}.
$$

**Proof.** Every reference failure is visited, so its expected saving is bounded before the fresh draw. The residual and these failures together cost at least $B$ in expectation. Each detection costs at least $m$ and each missed first hit adds a distinct rejection costing at least $r$. Hence
$$
\mathbb E Z\ge B+m\mathbb E J+r\mathbb E M.
$$
Divide by $\mathbb E J\in[(1-\alpha)S,S]$. The oracle attains equality in the ratio bound by optimizing every failure and buying the cheapest completion at every first hit. No unobserved continuation needs to be imputed.

If $U\ge0$, then $Z-mJ\ge0$ on every realization. The same lower bound holds for $\mathbb E[Z/J]$ since $(Z-mJ)/J\ge(Z-mJ)/S$ for $J>0$, assigning infinite cost per hit when $J=0$. Conditioning on successful runs or on zero misses can invalidate the argument. For raw cost alone we obtain
$$
\mathbb E Z\ge B+mS-\alpha S(m-r)_+.
$$
This follows from $J\ge S-M$ and is sharp for terminal hits with no continuation charges, by mixing unconditional rejection at the cheapest rejection length with the cheapest completion when $r<m$.

**Averaging over past decisions.** The path proof also works if, for each fixed reference path and visited reference check, the mixture over all histories induced by earlier random draws passes the null requirement. Freeze that history distribution and its menus when varying the current count. The current sample must remain fresh conditional on history and length. Every such check is reached, so its unconditional cost and risk are exactly those of the averaged menu. Pooling risk across different paths or checks has no such justification.

These are conditional cost bounds. They exclude selective sampling by image identity, multiple looks, changes to training or monitoring, and hardware effects outside the supplied prices. Price estimation error carries through to the bound. It gives no guarantee for a realized timing ratio or unseen paths.
