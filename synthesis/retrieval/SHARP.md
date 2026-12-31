# How much can observations improve a preplanned sequence of batches?

Each paid batch reveals which items are still wrong. How much can changing **which items** enter the next batch save when the number of lost witnesses is capped? The minimax saving is strictly below $20\%$ at positive prices. The supremum is $20\%$ over all panels and tariffs. We give the sharp bound for each cap and identify the unique panel dimensions that maximize it.

## Model and result

In the [repair game](../scale/REPAIR.md), a panel of $N=K+M$ items has $K\ge1$ old witnesses and $M\ge1$ outside items. An adversary fixes at least $K$ current errors, with at most $d$ old witnesses now correct, before the searcher's private randomization. Only group membership and the cap are given. A certificate requires observing $K$ distinct **current** errors. At cumulative sizes

$$
0=s_0<s_1<\cdots<s_L=N
$$

the searcher buys $s_i-s_{i-1}$ uninspected items for $b_i>0$ and then sees all their bits. Each price is independent of the chosen identities. The grid and prices are fixed in advance. The searcher stops at the first certificate and pays for the entire last batch.

Let $F$ denote the minimum worst-case expected bill over randomized permutations drawn before inspection. Let $V$ allow the choice of identities to depend on earlier batches. Both classes know the same grid and prices. Put

$$
D=\min(K,M),\qquad
w_a=\binom Ka\binom Ma,\qquad
Z_d=\sum_{a=0}^d w_a,\qquad
\mu_d=\frac{1}{Z_d}\sum_{a=0}^d a w_a .
$$

Here $\mu_d$ is the mean number of outside errors under a uniform placement of exactly $K$ errors subject to the cap. In particular $\mu_D=KM/N$ by symmetry.

**Theorem.** For $1\le d\le D$ put $a_d=\binom{4d}{2d}/\binom{2d}{d}^2$. Then

$$
1\le \frac{F}{V}\le R_d:=\frac{\min(d,\mu_D)}{\mu_d}
\le R_d^\ast:=1+\frac{1}{1+2a_d}\le\frac54 .
$$

For each $K,M,d$, the supremum of $F/V$ over grids and positive prices equals $R_d$. For each $d$, the largest $R_d$ over $K,M\ge d$ is $R_d^\ast$, uniquely at $K=M=2d$. The excess $R_d^\ast-1$ decreases strictly and is asymptotic to $1/\sqrt{2\pi d}$. Equivalently the sharp fractional saving at cap $d$ is $1/(2+2a_d)$ in the limit.

With $d=1$ and $K,M\ge2$, the sharp ratio is $1+1/(KM)$. This is at most $7/6$ away from $K=M=2$. For $d\ge2$ the sharp ratio is at most $53/44$. At $d=D$ uniform order is optimal. At $d=0$ inspecting all old items first is optimal and $F=V$.

The ratio compares two optimized worst-case costs. It does not bound the change in cost on a particular placement, the benefit of learning an initial ranking, or the value of adapting **batch lengths**.

## Proof of the parameter-specific upper bound

**A common lower bound.** Use the uniform placement law defining $\mu_d$. Under this law inspecting old items first maximizes the probability of completion at every deterministic inspection budget, even with individual feedback. We recall the [exchange argument](../scale/REPAIR.md). After any history, the remaining error set is uniform among sets of a given size with an upper bound on the remaining number outside. Induct on the remaining inspection budget, with zero budget or zero remaining errors immediate. For either first probe, the induction hypothesis allows an old-first continuation in both branches, using the same residual order. Extend the order past stopping for counting. Completion is equivalent to containing all remaining errors in the prefix. Replacing an outside item in that prefix by an available old item cannot reduce the count of covered admissible placements. Send any lost placement to the placement swapping those two memberships. It is admissible, newly covered and identifies its preimage. This proves the induction.

Batch feedback only restricts the policies. The expected bill sums $b_{i+1}$ times the probability of still needing an inspection after $s_i$, for $0\le i<L$. Consequently the old-first bill under this law lower bounds $V$.

**Two feasible fixed orders.** At a cut $K+r$ the old-first survival probability for exactly $a$ replacements, after independent uniform group shuffles, is

$$
T_a(r)=1-\frac{\binom r a}{\binom M a}.
$$

Use zero for impossible binomial coefficients. This probability increases weakly in $a$, while $T_a(r)/a$ decreases weakly for $a\ge1$. Indeed, take a uniform $b$-subset of outside positions and then a uniform $a$-subset of it for $1\le a\le b$. If the larger set has any member beyond $r$, the smaller retains a designated such member with probability $a/b$.

Write $\mathbb E_d$ for the weights $w_a/Z_d$ on $0\le a\le d$. The survival probability in the lower bound is $\mathbb E_d T_a(r)$. For old-first, the worst survival is $T_d(r)$. For a uniform permutation of the whole panel it is $\mathbb E_D T_a(r)$, by conditioning a uniform $K$-subset of ranks on its outside count. In either fixed order surplus errors can only hasten completion. The monotonicities imply

$$
T_d(r)\le\frac{d}{\mu_d}\mathbb E_d T_a(r),\qquad
\mathbb E_D T_a(r)\le\frac{\mu_D}{\mu_d}\mathbb E_d T_a(r).
$$

For the second inequality, $\mathbb E_d T_a(r)/\mu_d$ averages $T_a(r)/a$ with weights proportional to $a w_a$. Cutting off the upper tail at $d$ can only increase this average. Before $K$ probes all survival probabilities equal one. Choose old-first for $d\le\mu_D$ and uniform order otherwise. Summing the bounds over prices proves $F\le R_d V$.

The same upper bound holds if both classes can randomize over a common finite menu of grids before seeing any bits. Condition on the selected grid. The common prior lower bound applies on each grid, and the fixed rule can use the same distribution over grids. Adding a common probability of a pass that requires the full grid preserves the inequality.

**Unavoidable charges.** For a prescribed grid both classes pay $C=\sum_{i:s_{i-1}<K}b_i$ on every placement. The proof gives the stronger inequality $F-C\le R_d(V-C)$ by summing only over the remaining charges. If both rules also incur a common cost $H\ge0$, then

$$
\frac{F-V}{F+H}\le \left(1-\frac{1}{R_d}\right)\frac{F-C}{F+H}.
$$

Since $C\ge b_1>0$, setting $H=0$ shows $F/V<R_d$ whenever $R_d>1$. In particular, the saving $1-V/F$ is strictly below $1/5$. The interpretation with additional charges requires identical common costs and the same one-checkpoint game.

## Sharpness

Suppose $K,M\ge2$. Take cuts $(K,N-1,N)$ with prices $(\varepsilon,\varepsilon,1)$. For any strategy the expected bill differs from its probability of buying the final item by at most $2\varepsilon$. It suffices to solve that limiting game.

**Fixed order.** Let $p$ be the probability that the last item is old. Under uniform placement of exactly $a$ replacements the probability of buying the last item is

$$
p(1-a/K)+(1-p)a/M .
$$

Maximizing the affine expression over $a=0,d$ and minimizing over $p$ gives $\min(d/M,K/N)$. Indeed, the two lines in $p$ cross at $K/N$, and the value at $p=0$ is $d/M$. Old-first and a uniform order attain the respective bounds against arbitrary placements.

This fixed final-item value also follows from [Hellerstein and Lidbetter, Theorem 4](https://arxiv.org/abs/2104.10236). For old set $O$ and outside set $E$, the exact placements are bases of the matroid with rank $f(S)=\min(K,|S\cap O|+\min(d,|S\cap E|))$. Choosing a last item before inspection selects one coordinate of the inclusion vector. With unit weights the theorem gives the minimum of $f(S)/|S|$ over nonempty $S$, reached by $E$ or the full panel. The adaptive rule below can use observed bits to select that coordinate.

**Adaptive order.** The uniform prior lower bound at $N-1$ is $\mu_d/M$. To attain it, independently shuffle both groups. Buy $K-1$ old items and one outsider. Set $j$ to one plus the number of old corrections seen. With probability $p_j$ hold the remaining old item to the end, otherwise hold the last outsider in its shuffle. Ignore the first outside bit when choosing. Use $p_0=p_{d+1}=0$ and

$$
p_j=\frac{K}{j^2 w_j}\sum_{a=j}^d(a-\mu_d)w_a,\qquad 1\le j\le d .
$$

The sum equals $\sum_{a<j}(\mu_d-a)w_a\ge0$ because the lower-tail mean cannot exceed $\mu_d$. Replacing $\mu_d$ there by $\mu_D$ bounds the sum by $j^2w_j/N$, using

$$
(a+1)^2w_{a+1}-a^2w_a=(KM-Na)w_a.
$$

Hence $0\le p_j\le K/N$. Given exactly $a$ replacements, the last old item is correct with probability $a/K$, in which case $j=a$. Otherwise $j=a+1$. The last outside item is wrong independently with probability $a/M$. Relative to holding the outsider, the resulting probability of a final purchase is

$$
\frac{a}{M}-\frac{a^2 p_a}{KM}
+\frac{(K-a)(M-a)p_{a+1}}{KM}=\frac{\mu_d}{M}.
$$

Subtracting adjacent tail sums gives the equality, including $a=0,d$. Surplus outside errors cannot delay completion because the holding rule ignores outside outcomes. Dividing the two limiting values proves sharpness. If $K=1$ or $M=1$ the positive cap is unrestricted, and the upper bound already gives equality. The limiting prices establish a supremum over arbitrary tariffs. Measured or additive tariffs need not approach it.

## Which panel maximizes the ratio at a given cap?

Fix $d\ge1$ and compare each panel to $K'=M'=2d$, whose unrestricted mean is $d$. Use primes for quantities on this balanced panel.

**Case $d\le\mu_D$.** Here $R_d=d/\mu_d$. Since $N\ge4\mu_D$, for $1\le a\le d$,

$$
(K-a+1)(M-a+1)
=N(\mu_D-a+1)+(a-1)^2\ge(2d-a+1)^2 .
$$

Equality requires $N=4\mu_D=4d$, hence $K=M=2d$. Everywhere else $w_a/w_{a-1}>w'_a/w'_{a-1}$ after division by $a^2$. Write $p_a=w_a/Z_d$ and $p'_a=w'_a/Z'_d$. Since $p_a/p'_a$ increases strictly, the differences $p_a-p'_a$ sum to zero and change sign once, from negative to positive. Thus $\mu_d>\mu'_d$ and $R_d<R'_d$.

**Case $d\ge\mu_D$.** Summing the telescoping identity used in the holding rule gives

$$
1-\frac{1}{R_d}=1-\frac{\mu_d}{\mu_D}
=v\frac{w_d}{Z_d},\qquad v=(1-d/K)(1-d/M).
$$

Since $d/K+d/M\ge1$, the two nonnegative factors of $v$ sum to at most one. Hence $v\le1/4$, with equality only at $K=M=2d$. At $v=0$ the ratio is one. For $v>0$, the next step controls how $Z_d/w_d$ varies with the panel.

For $0\le j\le d$,

$$
(K-d+j)(M-d+j)\le (d-j)^2+dj/v .
$$

The difference of right and left is affine in $j$, with endpoint values $dN-KM$ and $(dN-KM)/v$, both nonnegative. At balance both vanish. Set $P_0=1$ and for $1\le j\le d$ define

$$
q_j=\frac{(d-j)^2v}{dj+(d-j)^2v},\qquad P_j=P_{j-1}q_j .
$$

In particular $P_d=0$. Multiplying the reverse weight ratios, for $1\le k\le d$,

$$
\begin{aligned}
\frac{w_{d-k}}{w_d}
&\ge\prod_{j=1}^k\frac{(d-j+1)^2v}{dj+(d-j)^2v}\\
&=\frac{d^2vP_{k-1}}{dk+(d-k)^2v}
=\frac{dv}{k}(P_{k-1}-P_k).
\end{aligned}
$$

Sum the inequalities and collect the coefficients of each $P_k$ to obtain

$$
\frac{Z_d}{v w_d}\ge \frac1v+d\sum_{k=1}^d\frac{P_{k-1}-P_k}{k}
=\frac1v+d\left(1-\sum_{k=1}^{d-1}\frac{P_k}{k(k+1)}\right).
$$

Each $q_j$, hence each $P_k$, increases weakly with $v$. The right side decreases strictly due to $1/v$. At $v=1/4$ all product inequalities are equalities. Thus the reciprocal deficit $Z_d/(v w_d)$ is uniquely minimized at balance, which uniquely maximizes $R_d$.

**Value and decay.** On the balanced panel the weights $\binom{2d}{a}^2$ are symmetric about $d$ and sum to $\binom{4d}{2d}$ by counting $2d$-subsets. Thus $2Z'_d=\binom{4d}{2d}+\binom{2d}{d}^2$. Substitution gives $1-1/R'_d=1/(2+2a_d)$, or $R'_d=R_d^\ast$. Cancelling factorials yields

$$
\frac{a_{d+1}}{a_d}
=\frac{(4d+3)(4d+1)(d+1)}{2(2d+1)^3}
=1+\frac{8d^2+7d+1}{2(2d+1)^3}.
$$

So $R_d^\ast$ strictly decreases from $R_1^\ast=5/4$ through $R_2^\ast=53/44$. Stirling's formula gives $\binom{2n}{n}\sim 4^n/\sqrt{\pi n}$, hence $a_d\sim\sqrt{\pi d/2}$. It follows that $R_d^\ast-1\sim1/\sqrt{2\pi d}$. This completes the proof. $\square$

**Small turnover.** For $1\le d\le\mu_D$ the bound has a convenient estimate. Put $\rho=d^2/((K-d+1)(M-d+1))<1$. For $a\le d$, $a\ge1$, the reverse weight ratio $w_{a-1}/w_a$ is at most $\rho$. If $A$ has law $w_a/Z_d$ on $0,\dots,d$, summing $w_a\le\rho^t w_{a+t}$ for $0\le a\le d-t$ gives $\Pr(d-A\ge t)\le\rho^t$. Sum over $t\ge1$ to obtain

$$
1-\frac{V}{F}\le1-\frac{\mu_d}{d}
\le\frac{\rho}{d(1-\rho)}
=\frac{d}{(K+1)(M+1)-d(N+2)}.
$$

For example, with $K=M=100$ and $d=5$ this caps the minimax saving at $5/9191$, below $0.055\%$, for every prescribed batch grid and price vector.

## One correction when the first batch has exactly $K$ items

The [priced batch theorem](../scale/BATCH.md) gives $V$ for $d=1$ and $s_1\ge K$, and the fixed-order comparison for $K\ge2$ and $s_1>K$. For the remaining boundary, take $K\ge2$, $s_1=K$, $L\ge2$, and write

$$
U=b_1+\sum_{i=1}^{L-1}b_{i+1}(N-s_i)/M .
$$

**Proposition.** In this case

$$
F=U-\min\left\{\frac{U-b_1}{KM+1},\frac{b_2}{KM}\right\},\qquad
V=U-\frac{U-b_1}{KM+1}.
$$

Thus $V<F$ exactly when $U-b_1>b_2(1+1/(KM))$. The second formula follows by setting $s_1=K$ in the priced batch theorem.

**Proof for fixed orders.** Let $p$ be the probability of omitting any old item at the first cut. When the old items are exactly the current errors, this costs at least $b_1+p b_2$. Under one uniform old correction and one independent uniform outside error, omitting one old item gives a first-cut completion probability of $1/(KM)$. Omitting more or omitting none gives zero. At any later interior cut $K+r$, missing one old item gives probability $(r+1)/(KM)\le r/M$, missing more gives zero, and including all gives $r/M$. Thus the second mean bill is at least $U-p b_2/(KM)$. Both lower bounds are attained by mixing old-first with a shuffled order that omits one old item at the first cut and includes it in batch two. Uniform group shuffles equalize placements in each class, and extra outside errors only help. Minimize the maximum of the two lines on $0\le p\le1$. $\square$

## Scope and checks

[Lidbetter](https://epubs.siam.org/doi/10.1137/120893938) treats unrestricted multi-object search with individual search costs. [Ghuge, Moondra and Singh, Theorem 2](https://arxiv.org/abs/2604.02611) give a nonadaptive approximation for certification under correlated distributions. [Nielsen, Rohwedder and Schewior, Theorem 1](https://arxiv.org/abs/2507.05877) establish a gap of two for two-sided evaluation of independent bits. [Tan, Xu and Nagarajan, Theorem 1.1 and p. 9](https://optimization-online.org/wp-content/uploads/2024/06/sequential_batch_testing.pdf#page=1) study batch setup charges and use a survival-weighted recurrence to price a fixed order. The comparison here uses a cap on replacements, a required one-sided certificate and fixed batch prices. It makes no claim about additive [identity-dependent costs](FIXED.md), hardware speed or the optimality of stable promotion across a training trajectory.

[The synthetic checks](test_sharp.py) use rational arithmetic for the inequalities and the holding rule. On small panels two separate numerical linear programs enumerate fixed permutations and adaptive action histories. Both include surplus-error placements. The adaptive program splits the probability of reaching an action sequence over possible next batches separately at each observed history.
