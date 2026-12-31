# When the searcher can also change the batch sizes

Changing the next purchase can be more valuable than changing the identities in an already planned purchase. With unrestricted length prices, even one possible replacement allows an unbounded advantage. With a fixed launch price plus a common price per item, the worst-case saving is below one fifth. With no informative cap, a separate optimal stopping problem gives the exact largest ratio over arbitrary edge prices.

## Experiment and policy classes

Use the same promised-failure [repair model](../scale/REPAIR.md). Of $N=K+M$ distinct items, $K\ge1$ are old witnesses and $M\ge1$ are outsiders. At least $K$ are currently wrong. At most $d$ old witnesses became correct, where $0\le d\le D=\min(K,M)$. An adversary fixes the placement before the searcher's private coins. A certificate requires observing $K$ distinct current errors, even if the promise already implies an unobserved bit.

A batch moves the cumulative number inspected from $u$ to $v>u$ at positive price $t_{uv}$. It reveals every purchased bit after payment. Every integer cut through $N$ is available. Stop immediately after the first batch yielding the certificate. Require every planned path to extend to $N$, so these rules can also be used when passes must be counted in full. All values below concern failure only.

Let $F$ be the minimum worst-case expected bill when both lengths and order are drawn in advance. Let $P$ precommit the lengths but adapt identities. Let $A$ adapt both. Thus $A\le P\le F$. The [fixed-grid result](../retrieval/SHARP.md) controls the first restriction on feedback, namely $F/P$, even with randomized partitions. We ask about $P/A$ and $F/A$.

In [Tan, Xu and Nagarajan](https://optimization-online.org/wp-content/uploads/2024/06/sequential_batch_testing.pdf#page=1), a setup price and per-item charges already lead to a comparison between adaptive and preplanned batch testing. Their stochastic model uses independent components and determines a function value. Here the placement is worst-case with a turnover constraint and the searcher owes a one-sided certificate. We make no originality claim for the dynamic programming principle or for setup costs.

## A sharp contrast for irregular prices

For $d\ge1$, write $\mu_d$ for the mean number of outside errors under a uniform placement of exactly $K$ errors satisfying the cap. The mass at $a$ is proportional to $\binom Ka\binom Ma$ for $0\le a\le d$.

**Theorem 1 (arbitrary prices).** For every tariff $F/A\le M/\mu_d$. Fix $M$ and $1\le d\le M$. Along $K=pM+1$ with integer $p$ tending to infinity, the supremum of each of $P/A$ and $F/A$ over positive prices depending **only on batch length** tends to $M/d$. Thus even for $d=1$ there is no constant bound on $P/A$ across panels.

**Proof.** Let $C$ be the cheapest price of reaching $N$. A precommitted path attaining $C$ costs at most $C$ on every placement. Under the uniform prior the probability that the very last item is needed is at least $\mu_d/M$, even with individual feedback. Indeed [old-first maximizes completion at each budget](../scale/REPAIR.md) and has last-item probability $\mu_d/M$. Extend any order after stopping for this argument. On reaching $N$ at least $C$ was paid.

For the matching limit take $M\ge2$, $p\ge2$, $B=M/\mu_d$ and $0<\epsilon<1$. Assign these length prices.

* Lengths $M$ and $K-1$ cost $\epsilon$.
* Lengths strictly below $M$ cost $B$.
* All remaining lengths cost one.

Every precommitted path contains a length other than the two cheap ones because $N$ leaves remainder one modulo $M$. At the first such edge a unit charge requires length at least $M+1$ and hence starts before $K$, so it is always paid. A charge of $B$ is paid with probability at least $\mu_d/M$ under the same prior. Condition on the path coins to get $P\ge1$. The full batch gives $F=P=1$.

Shuffle both groups. Take $K-M$ old and $M-1$ outside items in the first cheap batch. If more than $M$ hits are still required, buy the remaining $M+1$ at price one. Otherwise buy the remaining $M$ old items cheaply and, only if needed, the last outsider for $B$. Removing surplus outside errors cannot decrease the bill provided $2\epsilon<1$ and $B\ge1$. To see this directly, at fixed old correction count $a$ the expensive single-item continuation requires exactly $a$ outside errors, the last outsider wrong, and a correction among the reserved old items. The direct final batch occurs only if every remaining item is required, hence exactly $K$ errors exist, the last outsider is wrong and none of the reserved old items is a correction. Surplus placements pay just the two cheap charges.

The last outsider is wrong with probability $a/M$ on an exact placement. Independently, an old correction is reserved with probability at most $aM/K$. Consequently

$$
A\le 2\epsilon+\frac{d}{M}+\frac{d^2(B-1)}{K}.
$$

At fixed $M,d$, the weight of $a=d$ dominates as $K$ grows, so $\mu_d\to d$. Let $\epsilon$ tend to zero. For $M=1$ the upper bound itself tends to one. $\square$

For example $M=10$, $K=1001$, $d=1$ and $\epsilon=1/10000$ give $P/A>9$. This construction prices a singleton far above a large purchase. It is a warning about unrestricted tariffs, not an empirical speedup. It leaves the $d=0$ case aside because one can then certify at the cheapest reachable size of at least $K$ with a fixed order.

## Exact price envelope when the cap conveys no information

Now take $d=D$. Use the prior uniform over all $K$-sets of errors. At $u<N$ the probability of still needing a certificate is

$$
S(u)=1-\binom{u}{K}/\binom{N}{K}.
$$

No choice of identities affects this prior, even adaptively. For any precommitted path its prior bill is the sum of $t_{uv}S(u)$ over its edges. Shuffling all items uniformly attains that bill on every exact placement and can only finish earlier on surplus placements. Hence $F=P$ is the corresponding shortest path value.

Consider a game in which individual bits are free until one elects to buy the rest, at which point the bill is $1/S(u)$. At $N-1$ this purchase is compulsory if unfinished. A certificate obtained for free costs zero. Let $V(r,j)$ be the optimal prior cost when $r$ items remain and $j$ more hits are needed. Set $V(r,0)=0$ and $V(1,1)=1/S(N-1)$. For feasible states $r\ge2$, $j>0$, put

$$
V(r,j)=\min\left\{\frac1{S(N-r)},
\frac{jV(r-1,j-1)+(r-j)V(r-1,j)}r\right\}.
$$

Omit zero-coefficient terms. Denote $V(N,K)$ by $\alpha$.

**Theorem 2 (terminal purchase).** Over all positive edge tariffs the exact supremum of $P/A=F/A$ equals $1/\alpha$. The same supremum holds if, at each origin, longer batches must cost weakly more. It is always below $1/(1-\exp(-1))$.

**Proof of sharpness.** Let $h(u)$ be the minimum remaining sum of $t_{ab}S(a)$ on a path from $u$ to $N$. Thus $h(0)=P$, $h(N)=0$ and $h(u)-h(v)\le t_{uv}S(u)$. No monotonicity of $h$ is required.

Fix a level $z$ between zero and $P$. Simulate an arbitrary adaptive batch policy in the free inspection game. Whenever it proposes the first edge with $h(u)\ge z>h(v)$, buy the rest immediately at the origin. Before that edge reveal the simulated batches for free, ignoring intermediate bits until each planned endpoint. If the simulated policy finishes before crossing, the game ends for free. A final edge to $N$ on an unfinished path must cross if no earlier crossing occurred. An edge ending at $N$ therefore never needs to be simulated for free.

The expected charge is at least $\alpha$ under the exact prior. Integrate over $z$. Any purchased edge contributes to first crossings over a set of levels of length at most $\max(0,h(u)-h(v))$. Its integrated charge is therefore at most $t_{uv}$. Thus $A\ge\alpha P$.

Conversely set $t_{uN}=1/S(u)$ and every nonterminal price to $\epsilon\in(0,1)$. The direct path costs one and every fixed path pays one in expectation at its final edge alone. Implement the free-game policy using singleton batches for continuation and a uniformly random permutation. It costs at most $\alpha+N\epsilon$ on exact placements. Surplus errors cannot raise the expected terminal charge above $\alpha$. Indeed $V(r,j)$ is nondecreasing in $j$ by induction, coupling two uniform subsets by inclusion for the next draw. The recurrence can be extended to every $0\le j\le r$ for this comparison. With surplus errors the conditional chance of a hit is at least $j/r$, so each continuation has expected next value at most its prescribed prior value. Stopping costs that prescribed value. Induction proves the upper bound for all placements. $\square$

**Universal estimate.** Write $p=K/N$ and $m=\lceil1/p\rceil$. With $r$ items remaining and at least one hit required the game costs at least $1/(rp)$. This follows by tracking one designated remaining hit under the prior. Stopping now costs at least $1/(rp)$ by a union bound, and if one continues the hit remains with probability $(r-1)/r$. The base case is exact. At $r=m$ with two or more hits required the bill is at least one, since after one further draw a hit is still required and $(m-1)p<1$. Any earlier purchase also costs at least one.

Under the prior let $J$ count hits in the final $m$ positions, extending the permutation if needed. The preceding estimates give

$$
\alpha\ge\Pr(J\ge2)+\Pr(J=1)/(mp).
$$

The right side is the probability of at least one hit in a suffix of random length equal to $\lfloor1/p\rfloor$ or $\lceil1/p\rceil$, with mean $1/p$, drawn independently. This follows by deleting one uniformly chosen suffix location in the shorter case. With $l=\lfloor1/p\rfloor$, the probability of no hit is at most

$$
(1-p)^l(1-(1/p-l)p)=lp(1-p)^l
\le (l/(l+1))^{l+1}<\exp(-1),
$$

using sampling without replacement and then maximizing over $p$. This proves the estimate. $\square$

**Examples.** For $N=12,K=4$ the recurrence gives $\alpha=41603/52360<4/5$, so adaptive lengths alone can exceed the earlier twenty-percent ceiling. For $K=2$, once one hit remains, continuing to the penultimate item attains the designated-hit bound. Before the first hit the choice is a fixed cutoff with $r$ items left on the no-hit path. Paying if neither hit has appeared and using that bound otherwise gives

$$
\alpha=\min_{2\le r\le N}
\left\{\frac{r-1}{2N-r-1}+\frac{N-r}{N-1}\right\}.
$$

With $x=(r-1)/(N-1)$ the objective is $x/(2-x)+1-x$. Its continuous minimum at $2-\sqrt 2$ yields a limiting ratio $(1+\sqrt2)/2$ as $N$ grows.

## A uniform bound for launch plus item prices

**Theorem 3 (affine tariff).** Suppose $t_{uv}=v-u+\lambda$ with $\lambda\ge0$. Then $F/A<5/4$, including feedback about both lengths and identities. For $d\ge4$ the stronger bound $1-A/F<1/(d+1)$ holds. For $d=1$ the absolute gap $F-A$ is at most $1/K$. These are upper bounds, with no assertion of sharpness.

This model rescales any common positive per-item price to one. A zero item price with a positive launch charge has equal values by buying everything at once. At zero launch charge $A$ reduces to the [individual game](../scale/REPAIR.md) because feedback after every item is then available at no extra price.

### A prior lower bound valid for every first purchase

Let $G$ be the number of individual inspections required under the uniform capped prior by old-first. As above, it stochastically lower bounds all completion ranks under this prior. Conditional on $a$ replacements it equals $K$ plus the maximum of $a$ uniform outside positions, taking zero for no replacement. It also stochastically dominates the maximum of a uniform $d$-subset of all $N$ positions. To see this, compare outside counts. The weights of the $d$-subset are $\binom K{d-a}\binom Ma$. The ratio of the capped weights to these weights is nondecreasing, since the ratio of successive ratios is

$$
\frac{(K-a)(K-d+a+1)}{(a+1)(d-a)}\ge1.
$$

The normalized mass difference thus changes sign at most once from negative to positive, implying stochastic dominance. Couple nested outside subsets in order of size. The $d$-subset's old positions cannot exceed $K$. In particular $\Pr(G\le s)\le(s/N)^d$ and $\mathbb E G\ge d(N+1)/(d+1)$. Since $A\ge\lambda+\mathbb E G$ and $F\le N+\lambda$, this proves the result for $d\ge4$.

When the first batch ends at $s$, a rule pays at least the greater of $s$ and its individual completion rank, and at least one extra launch if that rank exceeds $s$. Condition on first-batch coins. This gives

$$
\begin{aligned}
A&\ge \mathbb E G+\lambda+H(\lambda),\\
H(\lambda)&=\min_{1\le s\le N}
\left\{\mathbb E\max(0,s-G)+\lambda\Pr(G>s)\right\}.
\end{aligned}
$$

$H$ is nonnegative, nondecreasing and concave, as a minimum of affine functions with nonnegative slopes.

**Corollary for nonlinear monotone prices.** If every batch of length $s$ has the same nondecreasing positive price $t(s)$, the unbounded gap in Theorem 1 disappears. In fact $F/A\le 2N/(N+d)$ for $d\ge1$. Let $g(i)$ be the cheapest price of reaching exactly $i$ from zero. Truncating a path proves monotonicity and concatenation gives $g(i)+g(N-i)\ge g(N)$. Under the prior the adaptive bill has mean at least $\mathbb E g(G)$, hence at least the mean of $g$ at the maximum of a uniform $d$-subset. This maximum has increasing or constant masses $\binom{i-1}{d-1}/\binom Nd$ at $1\le i\le N$. Pairing $i$ with $N-i$ among the interior positions gives conditional mean at least $g(N)/2$, since the higher price has at least as much mass. The final position has mass $d/N$. Thus $A\ge(1+d/N)g(N)/2$ while $F\le g(N)$. $\square$

### Single replacement

Let $J$ be the minimum mean cost of locating a single uniform target in the $M$ outside positions with the affine batch tariff. Before success all observations are misses, so a deterministic partition attains $J$. Adding all $K$ old items to the first such batch gives $F\le K+J$.

Choose one uniform old correction and one independent outside error. Reveal both groups in the order queried, as independent shuffled strings. Every rule must inspect through the last old error. Its expected old count is at least $K-1/K$. The outside item costs plus launches of batches containing outsiders have expectation at least $J$. Indeed one can simulate all old bits privately, and the resulting outside search is a valid randomized one-target policy. Ignoring any further charges gives $A\ge K-1/K+J$. Hence $F-A\le1/K$. For $K\ge2$, $K+J\ge K+1>5/K$ gives $F/A<5/4$. For $K=1$ the whole problem is an unrestricted single-target search. A uniform shuffle with an optimal partition is minimax. For $d=0$ the old set itself is a certificate.

### The two intermediate calculations

It remains to check $d=2,3$. Set $b=K$ if $K>d$, and $b=0$ otherwise. Write $m=N-b$ and

$$
c=\frac{d(m+1)}{d+1},\qquad
\rho=\frac{d}{K+1}\mathbf 1\{b>0\}.
$$

If $b>0$ take the old items first and shuffle the outside group. If $b=0$ shuffle the entire panel. Under the worst placement for these orders the individual completion rank is distributed as $b$ plus the maximum of $d$ uniform positions out of $m$. The [old-first loss bound](../scale/REPAIR.md) at unit prices implies $\mathbb E G\ge b+c-\rho$ for $b>0$, and for $b=0$ equality follows from uniformity. Thus $A$ is at least

$$
L(\lambda)=b+c-\rho+\lambda+H(\lambda).
$$

We need the following lower estimate.

$$
H(\lambda)\ge\lambda-
\frac{d^d}{(d+1)N^d}
\left(\lambda+\frac{b+d}{d+1}\right)^{d+1}.
$$

Indeed conditional on an outside count $a$ for $b>0$, write $F_a(s)=\Pr(G\le s\mid a)$. For $s\ge b$ it equals $\binom{s-b}a/\binom ma$, so the conditional expected early slack $\mathbb E\max(0,s-G)$ is $(s-b-a)F_a(s)/(a+1)$ by summing binomials. For $b=0$ use the same identity with $a=d$ on the whole panel. In both cases the slack is at least $(s-b-d)\Pr(G\le s)/(d+1)$ after averaging, also for $s<b$. Now bound the possible deficit below $\lambda$ by the maximum over $s\ge0$ of

$$
\left(\lambda+\frac{b+d}{d+1}-\frac{s}{d+1}\right)(s/N)^d
$$

where the coefficient is positive. Differentiation gives the estimate.

A first fixed strategy buys $b+x$ items followed if necessary by the remainder. Take $x=d-1+\lceil d(m-d+1)/(d+1)\rceil$. The chance of finishing at the first cut is at least $(d/(d+1))^d$ by multiplying the $d$ factors in $\binom xd/\binom md$. If $x=m$ use one batch. Since $x\le2m/3+1$ for $d=2$ and $x\le3m/4+5/4$ for $d=3$, the following are upper bounds on the fixed bill.

$$
\begin{aligned}
U_2&=b+23m/27+14\lambda/9+4/9,\\
U_3&=b+229m/256+101\lambda/64+135/256.
\end{aligned}
$$

These follow by subtracting the saved charge $(m-x+\lambda)\Pr(G_{\rm fixed}\le b+x)$ from $N+2\lambda$, with $G_{\rm fixed}$ the completion rank of the strategy under an exact worst placement.

**Two replacements.** For $0\le\lambda\le m/48$ use a different fixed strategy. With integer step $l\ge1$ choose the first cut uniformly among $b+1,\ldots,b+l$, advance in steps of $l$, and truncate at $N$. For a worst-case individual completion $b+y$ the mean overshoot is at most $(l-1)/2$ and expected additional launches equal $(y-1)/l$. Thus

$$
F\le b+c+\lambda+(l-1)/2+\lambda(c-1)/l .
$$

Taking $l=\max(1,\lceil\sqrt{2\lambda(c-1)}\rceil)$ makes the last two terms at most $\sqrt{2\lambda(c-1)}\le m/6$. Therefore $5L/4-F\ge b/4+1/6-5\rho/4>0$, using either $b=\rho=0$ or $b\ge3,\rho\le1/2$.

If $m=2$ the full batch already gives $5L/4-(N+\lambda)\ge b/4+1/2-5\rho/4>0$. For $m\ge3$ use concavity to compare $5L/4$ with $U_2$ on $[m/48,m/3]$. At either endpoint a lower bound on their difference is

$$
\frac b4+\frac7{18}-\frac{5\rho}4-\frac m{54}
+\frac{17\lambda}{18}
-\frac5{81}\frac{(b+2+3\lambda)^3}{N^2}.
$$

At $m/48$ the two linear terms involving $m,\lambda$ combine to $m/864$. The cubic quotient is at most $b+3+m/4096$. Indeed split $N=(b+3)+(m-3)$ and apply convexity of the cube to the weighted mean with numerators $b+2+3/16$ and $(m-3)/16$. Substitution gives a strictly positive bound for both allowed cases of $b,\rho$.

At $m/3$ the two linear terms give $8m/27$. The final subtracted term is at most $5N(5/3)^3/81<0.286N$ for $b=0$, and at most $5N(4/3)^3/81<0.147N$ for $b\ge3$. In the latter case $N\ge6$ and $b/4+8m/27\ge N/4$, giving strict positivity. At this same endpoint $5L/4-(N+\lambda)$ has the same lower bound with $7/18$ replaced by $5/6$ and $8m/27$ by $m/3$. That difference is nondecreasing thereafter, proving the claim.

**Three replacements.** For $m\le15$ we have $5L/4-(N+\lambda)\ge b/4+15/16-5\rho/4-m/16+\lambda/4\ge0$. The only possible equality has $b=0,m=15,\lambda=0$, where $U_3$ gives strict improvement. Otherwise $m\ge16$. On $[0,m/4]$ compare $5L/4$ with $U_3$ by concavity. At zero their difference is

$$
b/4+105/256-5\rho/4+11m/256>0 .
$$

At $m/4$ the difference is at least

$$
\frac b4+\frac{105}{256}-\frac{5\rho}4+
\frac{70m}{256}-\frac{135}{4096}N(1+3/N)^4 .
$$

The subtracted term is less than $0.066N$ for $N\ge16$. Since $b/4+70m/256\ge N/4$ and $\rho\le3/5$, the difference is strictly positive. For $5L/4-(N+\lambda)$ at $m/4$, the same estimate applies with $105/256$ replaced by $15/16$ and $70m/256$ by $5m/16$. The full-batch comparison persists at all larger prices. This completes the proof. $\square$

The affine bound is deliberately uniform. It neither predicts elapsed seconds nor treats synchronization and memory costs as affine without measurement. [Exact synthetic checks](test_lengths.py) test the stopping game, the irregular construction and the cost comparisons.
