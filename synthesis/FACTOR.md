# How much can extra free looks buy?

**The upper factor follows directly from a bounded prophet inequality.** The question specific to screening is whether a single valid policy can attain the extremal power profile when all looks come from one finite population.

## A direct reduction

[Hill and Kertz (1983), Theorem 3.2 and Proposition 3.3](https://digitalcommons.calpoly.edu/rgp_rsr/57/) characterize the attainable pairs of optimal stopping value $x$ and expected maximum $y$ for $n+1$ arbitrarily dependent observations in $[0,1]$. Their sharp upper boundary is $y=x[1+n(1-x^{1/n})]$. [Allaart, Lemma 3.2(ii) and Remark 3.3](https://sites.math.unt.edu/~allaart/papers/randomN.pdf#page=8) gives the same bound and explains the geometric example using observations that disappear after a random time.

Fix $d\ge 2$ and $0<\alpha<1$. Write $H$ for the optimal sequential saving and $G$ for the best saving from one look. Let $g_1\ge\cdots\ge g_d\ge g_{d+1}=0$ be rewards with $g_1>0$. Let $\pi_i$ be the optimal single-look power at level $\alpha$ for one common mixture of failures. Power is nondecreasing because a later test can ignore the extra observations. A sequential rejection by look $i$ is itself an eligible test at that prefix. Thus its cumulative power is at most $\pi_i$.

Use one uniform $U$ on $[0,1]$ and, in **reverse** order $i=d-j$, form

$$
Y_j=(g_i/g_1)\mathbf 1\{U\le\pi_i\},\qquad j=0,\ldots,d-1.
$$

After any initial zero rewards, the positive observations follow one deterministic path until they vanish permanently. For fixed random coins, each stopping rule therefore has a first planned stop on that path, with payoff zero if the process has already vanished. Its optimal value is $x=\max_i g_i\pi_i/g_1=G/g_1$. The nested events give $g_1\mathbb E\max_j Y_j=\sum_i(g_i-g_{i+1})\pi_i\ge H$. A blind level-$\alpha$ coin gives $x\ge\alpha$. Taking $n=d-1$ yields

$$
H/G\le1+(d-1)(1-\alpha^{1/(d-1)})\le1+\ln(1/\alpha).
$$

For the extremal powers $\pi_i=\alpha^{(d-i)/(d-1)}$ and rewards $g_i=\alpha/\pi_i$, this auxiliary process starts at $\alpha$. Each step multiplies the positive payoff by $1/q$ with probability $q=\alpha^{1/(d-1)}$ and otherwise sends it permanently to zero. This is the martingale from Hill and Kertz’s Proposition 3.3.

## Pricing and testing precedents

The variable $g_1\max_j Y_j$ has mean equal to the separate-power ceiling and optimal posted-price revenue $G$. [Hartline and Roughgarden, Theorem 1](https://theory.stanford.edu/~tim/papers/burning16.pdf#page=10) use equal-revenue values on $[1,h]$ with mean $1+\ln h$ and revenue one. [Abhishek and Hajek, Proposition 7 and Corollary 2](https://arxiv.org/pdf/1005.1121#page=12) obtain the exact finite expression in a related welfare comparison. For one buyer with $d$ possible values and value ratio $1/\alpha$, converting their worst fractional efficiency loss $\eta$ to $1/(1-\eta)$ gives the same factor.

[Tarima and Flournoy, Theorem 1(a)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9122302/) study sequential power under fixed spending for independent exponential-family data. The finite-panel construction in `SPENDING.md` needs one policy to approach all the separate prefix powers simultaneously. It uses a mixture of failures becoming distinguishable at different looks and flexible endpoint prices. This establishes sharpness for free observation against separately level-constrained looks. For a randomized length with a shared risk budget, the construction establishes the leading logarithmic term in successive limits. It leaves open finite-grid sharpness against that stronger comparator and gives no measured runtime guarantee.
