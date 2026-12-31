# What batching does to the repair problem

## When batching removes the adaptive advantage

Suppose at most one of the $K$ old witnesses is now correct on a failure. Write $M=N-K\ge1$. Fix cumulative batch sizes $K\le s_1<\cdots<s_L=N$ with $L\ge2$. Batch $i$ costs $b_i>0$ regardless of its contents. Select distinct items without replacement, seeing a batch only after paying for it. Stop on observing $K$ errors. Public sizes and prices are fixed, but group choices can depend on earlier batches. Define

$$
\begin{aligned}
r_i&=s_i-K,\\
X&=\sum_{i=2}^L b_i,\\
U&=b_1+\sum_{i=1}^{L-1} b_{i+1}(1-r_i/M),\\
g&=X-b_2(K-1)r_1 .
\end{aligned}
$$

**Priced batch theorem.** The minimax expected price on failures is

$$
V=b_1+\frac{X(U-b_1)}{X+\max(0,g)/(KM)}.
$$

If $K\ge2$ and $s_1\ge K+1$, the minimax value for a randomized fixed order is $U$. In this range changing the order after a batch helps strictly if and only if $X>b_2(K-1)(s_1-K)$.

**Proof.** Compare two distributions. In case zero all old items are errors and all outside items are correct. In case one exactly one uniform old correction and one independent uniform outside error occur. Let $T$ be the batch completing case zero, $p=\Pr(T>1)$ and $Q$ the mean cost after batch one in that case. Then $Q\le pX$.

Fix private coins. Under case one, reveal a shuffled bit string for each group in query order, breaking within-batch ties deterministically. This is valid even for adaptive queries because the unseen labels in each group remain exchangeable given earlier observations. The old correction rank $Z$ and outside error rank $H$ are independent uniforms on the respective groups. For $i<L$, completion by $s_i$ requires $H\le r_i$ or the exceptional pair $H=r_i+1$, $Z=K$. Indeed, buying more than $r_i$ outsiders leaves room for at most $K-1$ old items, all of which must be errors. In the exceptional case the observations before buying the outside error agree with case zero. That purchase commits at least $r_i+1$ outside items, forcing $T>i$ on the case-zero path. Averaging over coins, completion probability is therefore at most

$$
\frac{r_i}{M}+\frac{\Pr(T>i)}{KM}.
$$

At batch one, conditional on omitting any old item, the upper bound becomes $(r_1+1)/(KM)$. Omitting two makes completion impossible. With one omission the omitted item must be the correction and the outside error must be included. Buying all old items instead gives probability $r_1/M$. Summing the continuation charges with this sharper first bound gives the two mean costs

$$
\begin{aligned}
C_0&=b_1+Q,\\
C_1&\ge U+\frac{p b_2(K-1)r_1-Q}{KM}
\ge U-\frac{Qg}{KMX}.
\end{aligned}
$$

Minimizing their maximum over $0\le Q\le X$ gives the stated lower bound. Equivalently, put prior weight $\max(0,g)$ on case zero and $X$ on each of the $KM$ case-one placements. The normalized weighted average of the two bounds is at least $V$.

Shuffle both groups independently and uniformly. Old-first gives costs $(b_1,U)$. A second rule buys $K-1$ old and $r_1+1$ outside items first. If the initial old items reveal a correction, include the last old item in batch two. Otherwise defer it to the final batch. Fill the remaining slots from outside. This rule costs $b_1+X$ in case zero. In case one it attains the first bound for one omission. At every later interior boundary it completes exactly for $H\le r_i$ or the exceptional pair, giving cost $U-g/(KM)$. Extra outside errors can only hasten completion because the branch depends solely on the initial old bits. The shuffles give identical expectations for each placement within a case. Use old-first for $g\le0$. Otherwise choose the second rule with probability $(U-b_1)/(X+g/(KM))$ to equalize the two costs.

Finally, each fixed order omitting any old item at $s_i$ completes case one with probability at most $(r_i+1)/(KM)\le r_i/M$ when $K\ge2$ and $r_1\ge1$. This proves the fixed-order claim by averaging. $\square$

For $K=2$, $M=4$ and prices equal to incremental lengths, the sizes $(3,4,6)$ give $U=19/4$ and $V=60/13$. Changing the sizes to $(4,5,6)$ gives $U=V=19/4$. With one batch the price is simply $b_1$. If a checkpoint passes with fixed probability $\pi$ and passes require every item, the value becomes $\pi(b_1+X)+(1-\pi)V$ for the same partition. The [exact checks](test_batched.py) optimize over small adaptive decision trees. Neither a one-correction cap nor content-independent prices are established for the training runs.

## What can turnover alone guarantee with priced batches?

Consider one checkpoint. It fails with probability $q$ and otherwise requires a full count. Conditional on failure, at most $d$ of the $K$ old witnesses are correct and there are at least $K$ current errors. Within each outcome allow arbitrary placements chosen before private randomization. The rule sees only the bits it inspects, has no ranking beyond old membership and must expose $K$ current errors to reject. A batch advances the total number of distinct inspections from $u$ to $v$ on a grid $0=b_0<\cdots<b_m=N$. Its nonnegative price $t_{uv}$ is independent of which items it contains. All edges with $u<v$ are allowed. Predictions are invariant to batching.

Let $V_{\rm fixed}$ and $V_{\rm adaptive}$ be the minimum worst-case expected prices with a partition sampled in advance or with lengths chosen after each batch. Both rules may change the order between batches. The checkpoint outcome is hidden. Write $M=N-K$. Independently draw uniform subsets of sizes $K-d$ and $d$ from positions $1,\ldots,K$ and $1,\ldots,M$, respectively. Write $X,Y$ for their maxima, using zero for an empty set. For a random rank $Z$ define

$$
S_Z(u)=1-q\Pr(Z\le u),\qquad
D(Z)=\min_P\sum_{(u,v)\in P}t_{uv}S_Z(u),
$$

where $P$ ranges over increasing paths from zero to $N$. The earlier shortest path recurrence computes $D$. Let $g(u)$ be the cheapest path price from zero to **any** grid point at least $u$, including $g(0)=0$. This envelope is nondecreasing even when the cost of reaching a specific length is not. Put

$$
L=\sum_{i=0}^{m-1}\bigl(g(b_{i+1})-g(b_i)\bigr)S_{X+Y}(b_i).
$$

**Batch bounds.** We have

$$
\begin{aligned}
L &\le V_{\rm adaptive}\le V_{\rm fixed}\le D(K+Y),\\
(1-d/K)D(K+Y)&\le D(X+Y)\le V_{\rm fixed}.
\end{aligned}
$$

**Proof.** On failures place exactly $K-d$ old errors and $d$ outside errors uniformly and independently within the groups. Reveal each group's bits in the order queried. They are two independent shuffled strings because every unrevealed position in the same group remains exchangeable, even for a rule that interleaves them. Every failure must expose all errors under this distribution. The number of inspected items therefore reaches at least $X+Y$. On passes it reaches $N$. These requirements imply the lower bound $L$ by charging the increments of $g$ through the first grid point meeting the required rank. A rule with a precommitted path instead pays each nonnegative edge price whenever the required rank exceeds the edge origin. Conditioning on its initial coins and then minimizing over paths gives $D(X+Y)$ as a lower bound.

For the upper bound inspect the old group first, then an independently shuffled complement. If $a\le d$ old witnesses are correct, at least $a$ outside errors exist on failure. The outside rank required is stochastically at most $Y$. Indeed, retain any $a$ outside errors, then extend their uniform positions by $d-a$ positions chosen uniformly from the remainder. This can only increase the maximum rank needed. Equality in distribution holds with exactly $d$ old corrections and $d$ outside errors. Buying through the decisive rank on a minimizing path gives $D(K+Y)$. Finally $\Pr(X=K)=1-d/K$ and $X,Y$ are independent. Thus $S_{X+Y}(u)\ge(1-d/K)S_{K+Y}(u)$ for every edge origin. Minimize over paths to conclude. $\square$

**Illustration at measured prices.** Use the eight-observation mean indexed-batch prices from M1 development for each multiple of 1,024 through 12,288. The cheapest full paths cost $g(N)=10.1908425$ ms for the pooled model and $20.0925315$ ms for the two-segment model. Their rejection counts are $K=1294$ and $1308$. Set $q=1/2$ and try $d=16,128$. These are hypothetical assumptions. The [calculation](pricing.py) uses exact rational arithmetic. For compactness report rounded ratios $(L,D(X+Y),D(K+Y))/g(N)$. At $d=16$ these are

$$
\begin{aligned}
\text{Pooled}&\quad (0.9915880140,\,0.9968808350,\,0.9968809053),\\
\text{Two segments}&\quad (0.9908664537,\,0.9968957504,\,0.9968958196).
\end{aligned}
$$

At $d=128$ report each ratio as one minus its small deficit. In the same order the deficits are

$$
\begin{aligned}
\text{Pooled}&\quad (1.01961\times10^{-7},\,2.44304\times10^{-13},\,2.43916\times10^{-13}),\\
\text{Two segments}&\quad (1.14387\times10^{-7},\,2.35225\times10^{-13},\,2.34854\times10^{-13}).
\end{aligned}
$$

Even at $d=16$, no rule in this model can guarantee a 1% reduction against the cheapest full path on either tariff. The hard distribution hides replacements throughout the complement and supplies exactly the required number of errors. Real failures may contain many more errors, and margins may help locate them. The bound concerns validation prices alone. It neither forecasts elapsed training time nor limits methods that exploit additional information. [Small exhaustive tests](test_pricing.py) enumerate paths, placements and Bayesian decision trees.
