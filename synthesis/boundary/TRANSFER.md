# When can earlier starts justify a screen?

A screening rule can protect every passing panel and still lose time. This note gives a lower bound on **expected savings per check** for choosing a rule or falling back to full evaluation. It uses every recorded count and allows arbitrary dependence within a training start. It extends the random-slot argument in [Proposition A.2](../PRICE.md) to a confidence bound with an observed denominator.

## A confidence band for runs of unequal length

Observe a fixed number $m$ of independent, identically distributed starts. Start $i$ supplies $L_i$ complete panel counts $K_{ij}\in\{0,\ldots,N\}$, with $0\le L_i\le H$ for a known deterministic positive integer $H$. Assume $\mathbb E L_i>0$. A start may end at its first hit. Its length and its counts may be dependent. Define the source count law $P$, empirical law $\widehat P$ and observed effective mass $b$ by

$$
P f=\frac{\mathbb E\sum_{j=1}^{L_1} f(K_{1j})}{\mathbb E L_1},
\qquad
\widehat P f=\frac{\sum_{i,j} f(K_{ij})}{\sum_i L_i},
\qquad b=\frac{\sum_i L_i}{H}.
$$

Thus $P$ weights starts by length, then selects a uniform check within the chosen start. Write $F,\widehat F$ for the corresponding cumulative distribution functions. If $b=0$, abstain. The empirical law is then unnecessary.

Selecting one actual observation per cluster, as in [Gregg, Datta and Lorenz](https://pmc.ncbi.nlm.nih.gov/articles/PMC11220780/), would give every nonempty cluster equal weight. Selecting a slot among $H$ possible slots instead gives the desired length weighting. Related [importance-sampling CDF bounds](https://papers.neurips.cc/paper_files/paper/2021/file/c7502c55f8db540625b59d9a42638520-Paper.pdf#page=6) concern rewards observed under a different action policy. Here the random denominator comes from the number of checks in a run.

**Lemma.** Fix $0<\delta<1$ before sampling. Except on a set of start samples of probability at most $\delta$, either $b=0$ or

$$
\|\widehat F-F\|_\infty\le r_\delta(b)
=\min\left\{1,\sqrt{\frac{\ln(2e/\delta)}{2b}}\right\}.
$$

For the upper deviation $\sup_k(\widehat F(k)-F(k))$ alone, replace $2e$ by $e$. These are unconditional statements with a random radius. They need not hold conditional on the realized lengths.

**Proof.** Independently choose one of $H$ slots uniformly in each start and discard empty slots. Let $M$ be the number retained and $Y_1,\ldots,Y_M$ their counts in start order. One slot is occupied with probability $\mathbb E L_1/H$. Its joint probability of occupancy and a count at most $k$ is $(\mathbb E L_1/H)F(k)$. By independence across starts, given the set of occupied indices the retained counts are independent with law $P$. This remains true given $M$ alone, since the conditional law is the same for every such set of that size.

Define $Z(k)=\sum_{\ell=1}^M(\mathbf 1\{Y_\ell\le k\}-F(k))$. Given the original data, the slot averages satisfy

$$
\mathbb E_{\rm slot}M=b,\qquad
\mathbb E_{\rm slot}Z=b(\widehat F-F),
$$

using zero on the right when $b=0$. Set $X=\|Z\|_\infty^2/M$. Define all ratios with $M$ or $\sqrt M$ in the denominator as zero at $M=0$. For every $k$, conditional Cauchy–Schwarz applied to $\sqrt M$ and $Z(k)/\sqrt M$ gives

$$
|\mathbb E_{\rm slot}Z(k)|^2
\le b\,\mathbb E_{\rm slot} X .
$$

Hence $W=b\|\widehat F-F\|_\infty^2\le\mathbb E_{\rm slot} X$, with $W=0$ on empty samples. The conditional empirical CDF bound gives $\Pr(X>u\mid M)\le 2e^{-2u}$ for $u>0$. Apply [Reeve, Corollary 2](https://arxiv.org/abs/2403.16651) to the counts and their negatives, then take a union bound. For integer counts the reflected upper deviation at $-k-1$ is the original lower deviation at $k$.

For any fixed $a\ge0$, Jensen's inequality for the positive part and integration give

$$
\mathbb E(W-a)_+\le\mathbb E(X-a)_+
=\int_a^\infty\Pr(X>u)\,du\le e^{-2a}.
$$

Therefore $\Pr(W>a+1/2)\le2e^{-2a}$. Take $a=\tfrac12\ln(2/\delta)$ and use the deterministic bound of one on CDF distance. For the upper deviation alone replace $Z(k)$ by its positive part in $X$, using $(\mathbb E_{\rm slot}Z(k))_+\le\mathbb E_{\rm slot}(Z(k))_+$. The tail constant is then one, so take $a=\tfrac12\ln(1/\delta)$. $\square$

The factor $e$ in the tail bound is the standard positive-part comparison with a log-concave tail. See [Pinelis, Theorem 1.2 and Remark 1.3](https://doi.org/10.1214/EJP.v11-371). The slot selection is only a proof device. No random thinning is required in the estimator.

## A rule for choosing or declining a screen

Let $Q$ be the target count law per check. Specify a bound $\|F_Q-F\|_\infty\le\gamma$. For each candidate rule $p$, let $\widehat v_p(k)$ be its modeled expected saving conditional on $k$ and $v_p(k)$ the corresponding target value. Average over the prescribed order and policy coins. Assume an error bound $|v_p(k)-\widehat v_p(k)|\le\eta_p$ for every count and rule considered. Include full evaluation with both scores and $\eta$ zero. Use the same units and error accounting throughout.

For $b>0$ write

$$
d=\min\{1,r_\delta(b)+\gamma\},\qquad
V_p=\sum_{k=0}^{N-1}|\widehat v_p(k)-\widehat v_p(k+1)|,\qquad
B_p=dV_p+\eta_p.
$$

**Guarantee.** On the two-sided event in the lemma, simultaneously for all these policies,

$$
|Qv_p-\widehat P\widehat v_p|\le B_p .
$$

Indeed, write $a_k=\widehat v_p(k)-\widehat v_p(k+1)$. Summation by parts gives

$$
(\widehat P-Q)\widehat v_p=\sum_{k=0}^{N-1}a_k(\widehat F(k)-F_Q(k)).
$$

The triangle inequality bounds this term by $dV_p$. Averaging the score error under $Q$ adds at most $\eta_p$. This argument is deterministic on one CDF event, so it permits choosing schedules, mixtures and modeled score curves after seeing the counts. All chosen policies must still satisfy the separate panel risk requirements. If the shift and score bounds themselves hold jointly with probability at least $1-\delta'$, the combined failure probability is at most $\delta+\delta'$ without independence.

Choose a maximizer $p_*$ of $\widehat P\widehat v_p-B_p$ if the maximum is positive, otherwise evaluate in full. For a finite menu this always defines a rule. When $b>0$ the chosen expected saving is nonnegative on the stated event. For every competitor $p$,

$$
Qv_{p_*}\ \ge\ \widehat P\widehat v_p-B_p\ \ge\ Qv_p-2B_p,
$$

where $p_*$ means full evaluation if abstaining. The same reasoning can compare a screen to a fixed alternative by using their score difference and bounding its variation and error directly.

**Committed rules.** Under [the conservative charges](../PRICE.md), fixed nonnegative look prices and nonnegative, nonincreasing rewards, a committed lower-tail rule has nonincreasing score. Turn a uniformly chosen wrong item into a correct one in a uniform panel, keeping the same coins. Prefix counts increase weakly, so rejection can only move later or disappear. On crossing into a pass the reward vanishes and the full list is charged. Thus $V_p$ equals the score range. If all modeled scores are nonincreasing, the one-sided radius suffices for the lower certificate and abstention, since each $a_k\ge0$. Use the two-sided event for the regret comparison. Adaptive jumps can make scores nonmonotone. The full variation formula still applies. Choose the kind of band before sampling or allocate a joint error budget.

## Pricing uncertainty and limits

Freeze a rule, including its coins' distribution. If $A_i$ indicates a charged look and $C_i$ a correct stop there, the score is the conditional mean of $\sum_i(C_i g_i-A_i r_i)$. If each modeled reward is within $u_i$ of its target and each fee within $w_i$, unchanged conditional paths permit

$$
\eta_p=\max_k\sum_i\bigl[u_i\Pr_p(C_i=1\mid k)+w_i\Pr_p(A_i=1\mid k)\bigr].
$$

This follows by linearity and the triangle inequality. A wrong stop on a committed list includes its unvisited charges. For additive elapsed costs, if the baseline costs $t(N)$ and the path uses $D_h$ chunks of size $h$, an error at most $e_h$ in each $t(h)$ gives $\eta_p=\max_k\sum_h|\mathbf 1\{h=N\}-\mathbb E_p[D_h\mid k]|e_h$ by collecting coefficients. Add a separate bound for unmodeled timing interactions. This elapsed-cost formula credits actual work skipped on errors. Use the conservative score above when those savings must be excluded.

The observed mass satisfies $b\le m$. Forty starts with one check each and $H=2$ give $b=20$ and a two-sided 95% radius of about $0.3424$ before any shift. If each start repeats one random count $H$ times, the pooled CDF equals the CDF of just $m$ observations. Treating the $mH$ checks as independent can be arbitrarily optimistic. Choosing $H$ as the largest observed length after sampling is unjustified without additional control.

The confidence band concerns the law that generated the starts. It supplies no estimate of $\gamma$ or future price drift. A uniform permutation independent of the predictions makes the prefix law depend only on the final count. Nonuniform ordering, reused item identities or history-dependent actions may change the conditional score even at the same count. Model those conditional laws, bound the resulting discrepancy in $\eta_p$, or abstain. A bound per check does not cover unknown continuations after a missed hit, a changed validation grid or elapsed time per verified hit.

Run [the finite checks](test_transfer.py) from the repository root with `python -B -m unittest discover -s synthesis/boundary -p test_transfer.py`.
