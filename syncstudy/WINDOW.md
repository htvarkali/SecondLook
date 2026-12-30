# When is another validation read worth buying?

Fix a panel of $N$ binary correctness indicators, a passing count $T$ and a probability distribution on the full count $K$. This distribution can weight retained development checkpoints, including passing ones. Reveal the bits in a uniform random order independent of the potential prediction path. Let $X_i$ count successes through prefix $n_i$, with $0<n_1<\cdots<n_m<N$. A claimed hit always requires full verification.

Use full verification as the zero-payoff action. Early rejection on a failure saves one unit per remaining image. Early rejection on a passing checkpoint earns no such credit and costs a fixed $R\ge0$. Intermediate reads incur additional fixed nonnegative costs in the same units. Decisions at an observed prefix treat its read cost as sunk. The initial decision at zero observations pays for its first read if it requests one.

## Two reads

Write $X=X_a$ and $Y=X_b$ here for counts at **lengths** $a<b$. After rejecting at $X\le\ell$, the remaining choice is to finish directly or pay $h$ and reject at $Y\le c$. Among all rules based on the observed prefix, one optimal rule buys the second read exactly for $\ell<X\le U$, possibly an empty window.

**Proof.** Given $Y=y$, $X$ is hypergeometric with population $b$, successes $y$ and sample size $a$, independently of $K$. The likelihood ratio of adjacent counts is

$$
\frac{p(x+1\mid y)}{p(x\mid y)}
=\frac{(y-x)(a-x)}{(x+1)(b-y-a+x+1)}.
$$

It increases with $y$ on common support, and both support endpoints increase weakly. Thus the posterior of $Y$ shifts upward in monotone likelihood ratio order with $x$. This follows by multiplying the cross-product inequalities by the prior masses and normalizing. The same argument holds after restricting the prior to $Y\le c$. Likewise $K$ shifts upward with $Y$. Within a given count the ordered bit strings are equiprobable, so their arrangement provides no additional information.

Consequently $q(x)=\Pr(Y\le c\mid X=x)$ decreases weakly. So does

$$
u(x)=\Pr(K<T\mid X=x,Y\le c)
=\mathbb E[\Pr(K<T\mid Y)\mid X=x,Y\le c]
$$

where defined. The net gain is $g(x)=q(x)[(N-b+R)u(x)-R]-h$, or $-h$ when $q=0$. With $R=0$ this decreases weakly. For general $R\ge0$, writing $[z]_+=\max(0,z)$ gives

$$
[g(x)]_+=[q(x)[(N-b+R)u(x)-R]_+-h]_+.
$$

Both factors in the product are nonnegative and nonincreasing. Buying only on strictly positive gain gives the stated window on attainable counts.

**Why the positive part matters.** Take $N=20,T=12,a=5,b=10,\ell=0,c=2$, equal prior masses at $K=1,12$ and $R=h=1$. The ungated rejection probability at $K=T$ is at most $56/15504+66/184756<0.004$ by a union bound. At $X=1$ the likelihoods under the two counts are $1/4$ and $840/15504$, respectively. Rejection is certain under $K=1$ if the second read is bought, so $g(1)>0$. At $X=2$ only $K=12$ is possible and rejection requires drawing all five remaining failures. Hence $g(2)=-1-1/\binom{15}{5}$. At $X=3$ rejection is impossible and $g(3)=-1$. The signed gain rises while bypass remains optimal.

## Choosing among several future reads

Return to indices $i,j$ and fixed rejection cutoffs $-1\le c_i<T$. Include $n_0=0$ with $c_0=-1$. Given $X_i=x$, let $\pi_i(k\mid x)$ be the prior mass at $k$ reweighted by $\binom{k}{x}\binom{N-k}{n_i-x}$ and normalized. For $j>i$ the exact transition is

$$
P_{ij}(y\mid x)=\sum_k\pi_i(k\mid x)
\frac{\binom{k-x}{y-x}\binom{N-n_i-k+x}{n_j-n_i-y+x}}
{\binom{N-n_i}{n_j-n_i}}.
$$

Sum over feasible $k$ and take impossible binomial coefficients as zero. Earlier choices based on the prefix and independent coins carry no extra information conditional on its count. Set $p_i(x)=\Pr(K<T\mid X_i=x)$ and $r_i(x)=(N-n_i)p_i(x)-R[1-p_i(x)]$. With a fixed menu of future reads and cost $h_{ij}\ge0$, backward induction gives

$$
V_i(x)=\max\left\{0,\ \mathbf1_{\{x\le c_i\}}[r_i(x)]_+,
\max_{j>i}\left[\sum_y P_{ij}(y\mid x)V_j(y)-h_{ij}\right]\right\}.
$$

Omit the final term at $i=m$. For $x\ge T$ only passing counts are possible, so full verification is optimal with value zero.

## Two boundaries even with a missed-hit penalty

**Claim.** At any fixed stage the optimal actions in order of increasing attainable count are reject, buy a later read, then finish directly. Any region can be empty. Resolve equal values by choosing the last maximizer in the order reject, finish, then reads in increasing order of index. Force full verification at $x\ge T$. With the cost adjustment below, this describes the exact-arithmetic rule used in [jump.py](jump.py) on states of positive prior probability. It does not order the chosen destination within the middle region.

**Upper boundary.** The eligible positive reward decreases weakly. Each transition shifts upward with $x$ by the hypergeometric bridge argument above. Thus every continuation value decreases weakly whenever the later values do. Taking the maximum proves inductively that $V_i$ is nonincreasing. For $x<T$ direct verification wins exactly when all continuation values are strictly negative and rejection is ineligible or $r_i(x)\le0$. This defines an upper interval since $p_i$ decreases weakly. Forcing verification at $x\ge T$ preserves that interval.

**Sign preservation.** For any $j>i$ write $P_x(y)=P_{ij}(y\mid x)$. The same bridge argument gives

$$
P_x(y)P_{x'}(z)\ge P_x(z)P_{x'}(y)
\qquad (x<x',\ y<z).
$$

Suppose $f$ is positive on a lower interval and nonpositive elsewhere. Its expectation under $P_x$ is also positive on a lower interval. Indeed, let $L_x$ and $M_x$ be the expectations of its positive and negative parts, both nonnegative. Multiply the displayed inequality by $[f(y)]_+[-f(z)]_+$ and sum to get $L_x M_{x'}\ge M_x L_{x'}$. If $L_x\le M_x$ and $M_x>0$, this implies $L_{x'}\le M_{x'}$. If both vanish, stochastic ordering keeps the higher row out of the positive lower interval. This argument permits gaps in the attainable counts.

**Lower boundary.** A difference of decreasing values need not decrease. Instead define $D_i=r_i-V_i$ even at ineligible states. For every $A>0$ and $B\ge0$ we show by backward induction that

$$
D_i(x)+A p_i(x)+B
$$

is positive on a lower interval and nonpositive elsewhere. Subtract each available action value from $r_i$ and add $A p_i+B$. The result is the minimum of

* $r_i+A p_i+B$ for direct verification,
* $A p_i+B$ if eligible for rejection,
* $\mathbb E[D_j(X_j)+(A+n_j-n_i)p_j(X_j)+B+h_{ij}\mid X_i=x]$ for each later read.

The last identity uses $\mathbb E[p_j(X_j)\mid X_i=x]=p_i(x)$. Indeed, the earlier count carries no information about $K$ given the later one. The first term decreases weakly. The second term can only be nonpositive when $p_i=B=0$, in which case the first is already nonpositive. Every term in the last group has the required sign pattern by induction and sign preservation. The positive set of their minimum is the intersection of lower intervals. At $i=m$ the last group is empty, establishing the base case.

Finally subtract the best of direct verification and all later reads from $r_i$. This uses the same minimum with $A=B=0$ and the eligible-rejection term omitted. Every later coefficient $n_j-n_i$ is strictly positive, so the induction applies. The resulting gap is strictly positive on a lower interval. Intersecting with $x\le c_i$ gives exactly the rejection region under the stated tie rule. Together the boundaries prove the claim. Off-support actions and floating-point tie errors are outside this structural statement.

For $R=0$ an eligible immediate rejection weakly dominates continuation. On every failing path any later rejection saves fewer images, and on passing paths neither earns credit. No future read has negative cost.

## Accounting for a displaced full read

The executable charges one common fee $h$ for each read **in excess of** a single full-panel read. On a rejection the final read disappears, so the immediate reward in the preceding induction becomes $r_i+h$. In particular, rejecting on the first read costs zero extra reads. This modification preserves the proof when $R\ge h$. The same constant cancels from every difference $r_i-\mathbb E[r_j\mid X_i]$, and at $p_i=B=0$ the direct term is $h-R\le0$. At $x\ge T$ rejection remains ineligible. The two-read calculation likewise adds $h$ to the reward conditional on rejection, preserving the positive-part argument. The introductory example chooses direct completion at ties. The multi-stage rule favors another read at ties.

## Risk and scope

Fix all cuts in advance and certify the probability of **any** crossing $X_i\le c_i$ at $K=T$ under a common uniform order. Adding successes under the same permutation can only remove crossings, so the certificate covers every $K\ge T$. A policy that skips reads or declines eligible rejections can reject only inside this event, even if its own rejection event is nonmonotone. For a passive order-invariant training path this protects the first qualifying check on the specified grid, per start. Reusing the order across checks requires no independence for that single-event argument.

For randomized grids, draw a component independently of the bits and the training path before observing any prefix. If component $s$ has probability $w_s$ and full-grid crossing risk $q_s$ at $T$, the bound is $\sum_s w_s q_s$. An individual component may exceed the budget. Each adaptive policy must stay inside its own component's crossing event and use the certified mixing weights. Selecting the component after observing a prefix would require a new argument.

The optimality result assumes a fixed prior, count-only observations, fixed read menus and costs, and no information from earlier checkpoints. It does not optimize the cuts, certify measured runtime, or model state-dependent recovery after a missed hit.
