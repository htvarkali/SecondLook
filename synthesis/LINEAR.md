# Linear prices leave a gap from the flexible-price bound

Use the [free-observation model](SPENDING.md). Fix $0<\alpha<1$, $1\le T<N$ and $d\ge2$ positive proper prefix lengths $n_1<\cdots<n_d$. A single policy serves a distribution $w$ of failing counts $k<T$. Let $H$ be its best sequential expected reward under rejection risk at most $\alpha$ at every passing count. Let $G$ be the best single look, with that level required at each chosen length. Write $m_i=N-n_i$ and
$$
B_d(a)=1+(d-1)(1-a^{1/(d-1)}).
$$

**Theorem.** With per-image savings $g_i=m_i/N$, for every fixed $d\ge3$ there exists $\eta(\alpha,d)>0$ such that
$$
\frac HG\le B_d(\alpha)-\eta(\alpha,d)
$$
uniformly in $N,T$, the grid and $w$. For $d=2$ the supremum is $B_2(\alpha)=2-\alpha$. The proof gives no numerical value of the uniform gap.

## What approaching equality would require

First allow arbitrary nonincreasing rewards $g_1>0$, $g_d\ge0$, with $g_{d+1}=0$. Write $\pi_{ki}$ for the best single-look power at $k$ and $\pi_i=\sum_k w_k\pi_{ki}$. One randomized lower tail attains all the powers at each look. If $Q_{ki}$ is the chance of rejection by $i$ for a sequential optimizer, put $Q_i=\sum_k w_kQ_{ki}$. The event of rejecting by $i$ is a test at that look, so $Q_{ki}\le\pi_{ki}$. The finite-grid argument in [SPENDING.md](SPENDING.md) gives
$$
G=\max_i g_i\pi_i,\qquad
H=\sum_i(g_i-g_{i+1})Q_i,\qquad
H/G\le 1+\sum_{i<d}(1-h_{i+1}/h_i)\le B_d(G/g_1),
\quad h_i=\max(g_i,G).
$$

**A strict finite-panel bound.** Put $b=\min(\alpha,1-\alpha)$. At look one, rejecting with probability $\alpha+b(T/N-X_1/n_1)$ is valid and earns power $\alpha+b(T-k)/N$. Hence even for flexible rewards
$$
H/G\le B_d(\alpha+b/N)<B_d(\alpha).
$$
This alone permits the gap to vanish as $N$ grows.

Suppose $H/G\to B_d(\alpha)$ along some sequence. Then $N\to\infty$. Normalize $g_1=1$ by rescaling all rewards. Necessarily $G\to\alpha$. The ratios $h_{i+1}/h_i$ have product $h_d/h_1\ge G$. Equality in the arithmetic-geometric mean bound forces each ratio to tend to $r=\alpha^{1/(d-1)}$, since every subsequential limit must have product $\alpha$ and equal entries. Thus $g_i\to r^{i-1}$ for $i<d$, and $\limsup g_d\le\alpha$.

In fact $g_d\to\alpha$. In the bound, the part of the penultimate reward drop below $G$ was valued at power one. Its slack is $(G-g_d)_+(1-Q_{d-1})$ for large $N$, since $g_{d-1}>G$. This must vanish and $\limsup Q_{d-1}\le\lim G/g_{d-1}=r<1$. All reward drops now have positive limits, so the slacks in replacing $Q_i$ by $\pi_i$ vanish too. The final term satisfies $\min(g_d,G)-g_d\pi_d\to0$. Consequently
$$
\pi_1\to\alpha,\qquad Q_1\to\alpha,\qquad Q_d\to1,\qquad
\limsup\pi_2\le\alpha/r<1\quad(d\ge3).
$$
Here the first limit uses $\alpha\le\pi_1\le G$. For linear prices the reward ratios also imply
$$
\liminf n_2/N\ge1-r>0,\qquad m_d/m_1\to\alpha>0. \tag{1}
$$
Only positive lower bounds on these two fractions are needed below.

## Why those limits are incompatible

Assume $d\ge3$. The $w$-mean of $(\pi_{k1}-\alpha)+(1-Q_{kd})$ tends to zero. The mean of $1-\pi_{k2}$ stays bounded away from zero. Since all these summands are nonnegative and bounded, a set of types with $\pi_{k2}\le1-c$ has mass bounded below for some fixed $c>0$. Select a type $k$ in that set minimizing the first sum. Along the sequence
$$
\pi_{k1}\to\alpha,\qquad \pi_{k2}\le1-c,\qquad Q_{kd}\to1.
$$
The selected type may vary with the panel.

Write $p=T/N$, $\Delta=T-k\ge1$ and $v=m_1p(1-p)$. At any look the target count variance is $n_im_ip(1-p)/(N-1)\le v$. At $k$ it is at most $v+\Delta$ by the unit Lipschitz bound for $u(1-u)$ on $[0,1]$. At look two the means differ by $n_2\Delta/N$, at least a fixed multiple of $\Delta$ by (1). Therefore
$$
\Delta=O(1+\sqrt v).
$$
Otherwise on a subsequence the lower-tail test at the midpoint of the two means would have both errors tending to zero by Chebyshev, contradicting $\pi_{k2}\le1-c$. Pass to a subsequence where $v$ either diverges or stays bounded.

**Diverging $v$.** At the final look put $m=m_d$ and $y=T-X_d$. Under the target, $|y-mp|\le A\sqrt v$ holds except with probability at most $1/A^2$. Choose $A$ with $1/A^2<1-\alpha$. On this event the likelihood ratio of any observed word is
$$
\frac{\Pr_k(\mathrm{word})}{\Pr_T(\mathrm{word})}
=\frac{\binom m{y-\Delta}\binom NT}{\binom my\binom N{T-\Delta}}
=\prod_{j=0}^{\Delta-1}
\frac{y-j}{T-j}\frac{N-T+j+1}{m-y+j+1}.
$$
Both $mp$ and $m(1-p)$ are at least $mp(1-p)$, a fixed multiple of $v$ or larger by (1). Thus $y\ge\Delta$ eventually. For some constant $C$, each factor is at least
$$
\frac{mp-C\sqrt v}{Np}\frac{N(1-p)}{m(1-p)+C\sqrt v}
\ \ge\ 1-O(v^{-1/2}).
$$
There are $O(\sqrt v)$ factors, so the product is bounded below by a constant $c_0>0$. The same comparison holds with independent policy coins. The target probability of this event and no rejection is at least $1-\alpha-1/A^2$. Hence $1-Q_{kd}\ge c_0(1-\alpha-1/A^2)>0$, a contradiction. This includes panels where every look approaches a census while the remaining variance scale grows.

**Bounded $v$.** Here $\Delta$ is bounded. For the first count let $D$ be the total variation distance between its laws under $k$ and $T$. For a set $E$ attaining the positive difference, the test $\alpha+b(\mathbf1_E-\Pr_T(E))$ has power $\alpha+bD$ at target level $\alpha$. This auxiliary test needs validity at the target alone. The optimal lower tail at this level dominates it at $k$ and is valid at every passing count, so $\pi_{k1}\ge\alpha+bD$. Thus $D\to0$. Conditional on count the word is uniform under both laws. Consequently $|Q_{k1}-Q_{T1}|\le D$. In fact $Q_{T1}\to\alpha$, since $Q_1\to\alpha$ and the same total variation estimate averaged over $w$ is at most $(\pi_1-\alpha)/b\to0$.

Let $s=n_1\Delta/N$ be the difference of the first count means. Subtract the target mean and apply Cauchy-Schwarz to the difference of the two probability masses, using their sum as weight. This gives
$$
s^2\le 2D(2v+\Delta+s^2).
$$
Hence $n_1/N\to0$. Since $m_1/N\to1$, the target minority count $\min(T,N-T)\le 2Np(1-p)$ is bounded. The same bit occurs only a bounded number of times at $k$ because $\Delta$ is bounded.

Consider the prefix containing only the target majority bit. If there are $a$ minority bits in the panel, its probability at look $i$ is $\binom{m_i}a/\binom Na$. Under both laws this tends to one at the first look and stays bounded away from zero at the last by (1). On the all-majority word at the last look, the coin probability of first-look rejection tends to $\alpha$, since the first word is fixed and $Q_{T1}\to\alpha$. The probability of any additional rejection on that word tends to zero because its target mass stays positive and the remaining target budget is at most $\alpha-Q_{T1}\to0$. The conditional coin probabilities are identical under $k$. Hence a positive mass at $k$ escapes rejection, again contradicting $Q_{kd}\to1$.

These contradictions exclude every sequence approaching $B_d(\alpha)$ and prove the uniform gap. They also apply to other reward models if both fractions in (1) stay bounded below.

## Two boundary checks

**Two looks.** Fix $p\in(0,1)$, $T=\lfloor pN\rfloor$, $k=T-\lfloor N^{3/4}\rfloor$, $n_1=1$, $m_2=\lfloor\alpha N\rfloor$. First-look total variation tends to zero, while the second reward tends to $\alpha$, so $G\to\alpha$. The midpoint test at look two has target risk $a=o(1)$ and failure power $1-o(1)$ by Chebyshev. Reject independently with probability $\alpha-a$ at look one and apply that test to survivors. This gives $H\to\alpha+(1-\alpha)\alpha$.

**Why separate powers can mislead.** Take $T=1,k=0$. At any length the all-zero prefix has target mass $g_i$ and failure mass one. Thus $\pi_i=\min(1,\alpha/g_i)$. Choosing $m_i/N\to r^{i-1}$ makes the separate-power bound $\sum_i(g_i-g_{i+1})\pi_i$ approach $B_d(\alpha)G$. Yet $H=G=\min(g_1,\alpha)$ exactly. If a policy first rejects with probability $z_i$ at look $i$ under $k=0$, the all-zero words alone contribute $\sum_i g_i z_i$ to target risk. That sum is its entire failure reward. A single first-look test attains the resulting bound.
