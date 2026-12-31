# Strict gains from a second look and from side information

Use the experiment of [Appendix E](UPPER.md), with failure share one unless specified otherwise. Keep the risk cap on passing panels even when performance is measured entirely on failures. The two constructions below change different aspects of the observation process.

## A strict separation at one percent risk

**Theorem.** At $D=0.38$ and $\alpha=0.01$, the best single critical price is between $0.01321312$ and $0.01321313$. A deterministic first time and an optional second time achieve a price above $0.01321451$. The strict gap persists for all sufficiently large uniform panels in the local limit, even with a cap at every passing count. These prices are fractions of the full panel cost.

**Construction.** Write $x=D\sqrt t=0.2553$ and $h=D\sqrt{s-t}=0.13342$. Let $Z_1$ and $Z_2$ be the standardized first observation and standardized new increment. They are independent normals with unit variance, both centered at the boundary pass and with means $(x,h)$ on failure. Use the thresholds
$$
a=2.33722677,\qquad b=2.29510232,\qquad c=0.67772600.
$$
Reject immediately if $Z_1\ge a$. Complete without a further look if $Z_1<b$. Otherwise buy the second observation and reject precisely when $Z_2\ge c$. For $J(v)=\Phi(v-b)-\Phi(v-a)$ the risk, reward and mean number of visits are
$$
\begin{aligned}
P(\mathrm{reject})&=\Phi(-a)+J(0)\Phi(-c)<0.01,\\
B_F&=g(t)\Phi(x-a)+g(s)J(x)\Phi(h-c),\\
\mathbb E_F L&=1+J(x).
\end{aligned}
$$
The [certificate](lower.py) bounds the risk and $B_F/\mathbb E_F L$ using the same rational normal integrals as [Appendix E](UPPER.md). A one-look test at signal $x$ with cutoff $2.32634788$ gives the stated lower bound on $G$.

**All first times.** For the upper bound put $A=0.01321313$ and $z_0=2.32634787<\Phi^{-1}(0.99)$. It suffices to lower-bound
$$
R(v)=A(1+v^2/D^2)-\Phi(v-z_0)
$$
strictly above zero on $v\ge0$. The quadratic term alone exceeds one for $v\ge4$. On $[0,4]$, $|R''|\le 2A/D^2+1<2$. Linear interpolation on an interval of width $w$ incurs error at most $w^2/4$. The verifier bisects until both endpoint lower bounds exceed that error on every interval. This compares to a continuum of first times. The witness improves the price by only about one hundredth of one percent. It does not estimate the optimal adaptive gain.

**Passing populations.** For a panel with $j$ correct among $n$ items use the observed value
$$
W_N(f)=\frac{fT-j}{(1-f)\sqrt{Np(1-p)}},\qquad f=n/N,
$$
at the two rounded fractions. Standardize the first value and the difference by the corresponding square roots of the information time and time increment. For any sequence of passing totals $K\ge T$, take a subsequence with $(K-T)/\sqrt{Np(1-p)}$ converging to $d\in[0,\infty]$. For finite $d$, the first count has the hypergeometric normal limit. Given that count in its central $N^{2/3}$ window, the next count is hypergeometric on the remaining population. Its conditional mean in the transformed difference is exactly $-(K-T)(s-t)/\sqrt{Np(1-p)}$ at the rounded times. Its conditional standardized variance tends to one and its normal limit is uniform in that window by the same subsequence argument as in Appendix E. Hence the two standardized variables converge to independent normals with means $-d\sqrt t,-d\sqrt{s-t}$. The rejection event increases in each of these two coordinates. It follows that the largest limiting risk is at $d=0$. For infinite $d$ the first standardized mean tends to minus infinity with bounded variance, so even reaching $b$ has vanishing probability. The strict slack in the risk inequality thus protects all passing totals eventually, without assuming finite-sample monotonicity of the increment in the early bits. On failures the same argument gives means $(x,h)$. Combine this with convergence of the best single price in Proposition 5.

The price comparison for this witness also holds at every fixed positive failure share when only actual visits are charged. Indeed $J(v)$ increases for $v\le x<b$, so the subsequence argument bounds the probability of an extra visit on passing panels by $J(0)+o(1)<J(x)$. The mean visits are at most $1+J(x)+o(1)$. The gross reward and the uniform single price both acquire the failure share as a common multiplier.

## Why the band works

At any first time attaining $G$, use the boundary upper-tail probability $U=\Phi(-Z_1)$. It is uniform under the boundary and has failure distribution function $F(v)=\Phi(\Phi^{-1}(v)+x)$. Fix a second increment test with null probability $\beta=\Phi(u)$ and power $\pi=\Phi(u+h)$. For sufficiently small $e>0$, stop for rejection at $U\le\alpha-\beta e$, and buy the increment on the adjacent interval of width $e$. Otherwise complete. This keeps boundary risk exactly $\alpha$. Differentiating reward divided by expected visits at $e=0$ gives
$$
F'(\alpha)\{g(s)\pi-g(t)\beta-G\}.
$$
Thus $H(t,s)>G$ at a maximizing first time suffices for a strict gain. By Appendix E, $H(t,s)\le G$ at all pairs suffices for equality. Neither implication classifies all intermediate signals.

**A family of separations.** Take $D^2=20\alpha$ and let $\alpha$ tend to zero. The single-look optimizer has positive signal $x$, since the objective has positive derivative at zero. As $G\ge\alpha$,
$$
x^2\le 20\Phi(x-z)\le20,\qquad x^2\le20\Phi(\sqrt{20}-z).
$$
The normal tail bound implies $zx\to0$ and hence $\Phi(x-z)/\alpha\to1$ by the normal tail ratio. Therefore $G/\alpha\to1$ and $g(t)\to1$. Choose $h=D^2$ and $u=-1$. Since $s-t=D^2$, the increment advantage satisfies
$$
\frac{g(s)\Phi(-1+h)-g(t)\Phi(-1)}{\alpha}
\to20[\phi(1)-\Phi(-1)]>1.
$$
The derivative is positive for every sufficiently small fixed cap along this curve. The order of limits is important. First fix a cap and its signal, then grow the panel. A slight increase in the first rejection threshold gives strict null slack by continuity while preserving the strict gain.

## A larger change from inspecting a known group

**Theorem.** With one percent risk there are panels for which one look using a known group affords over six times the critical price of any uniform adaptive screen. This compares access to different information and presumes the group is available. It makes no assertion that learning a group is free.

Fix a set containing fraction $1-m$ of the panel, chosen before the complement permutation. In one read, inspect all its members and a uniform fraction $f'$ of the complement. Conditional on the observed number $c$ correct in the group, a passing panel needs at least $T-c$ correct in the complement. Use a randomized lower-tail test there at that total. If passing is impossible, reject. If every completion passes, never reject. Stochastic order proves the cap for every fixed passing pattern, however the group was chosen, provided the remaining order is uniform conditional on the group and pattern.

Suppose that on the failing panels the fraction correct in the complement tends to $q\in(0,1)$, the total shortfall is still $D\sqrt{Np(1-p)}+o(\sqrt N)$ and the group count is fixed for each $N$. The remaining shortfall is unchanged. Its standardized value now tends to
$$
D'=D\sqrt{\frac{p(1-p)}{m q(1-q)}}.
$$
Writing $t'=f'/(1-f')$, the gross reward tends to
$$
m g(t')\Phi(D'\sqrt{t'}-z).
$$
This expression charges every group member, including on rejection. The optimal conditional one-look limit among such fractions is $mG_\alpha(D')$. The ungrouped comparison is against policies seeing only the ordered correctness bits of a uniformly shuffled panel. They cannot use example identities or a group label.

Take $p=0.9$, $m=0.82$, $q=0.99$ and $D=0.35$. Feasibility follows from $0<p-mq<1-m$. For example round the complement total to $mqN$ and place the remaining correct items in the group. At $t'=4$, $2D'>2.3264>z$, so the one-read reward exceeds $0.082$. In contrast, Appendix E and the [rational check](lower.py) give an ungrouped adaptive price below $0.013$. The strict ratio transfers to sufficiently large finite panels. With a failure share of $0.99$ the same comparison holds, since $0.10123D^2<0.99G$ by evaluating the candidate $x=0.21$ with the same rational integral bounds. Both critical prices then include the same failure share.

This is an existence result with a particularly concentrated error pattern. It suggests checking whether observable difficulty reduces variation enough to repay the cost of the inspected group. There is no automatic benefit. When $q=p$, for example, each positive uniform time $t$ can be compared with $t'=mt$. They have the same signal, but $m/(1+mt)<1/(1+t)$ for $m<1$. The group then strictly lowers the best single price.
