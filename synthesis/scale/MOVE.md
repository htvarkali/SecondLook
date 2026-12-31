# Moving current errors to the front

A validation panel with $N$ items passes if it has at most $E$ errors, where $0\le E<N$. Put $K=E+1$. Each failing checkpoint admits a certificate consisting of $K$ distinct **current** errors. Retain their identities to decide what to inspect next time. Every chosen item is scored again. No past prediction licenses a current rejection.

## Which decisions can change the next order?

The implementation scores its first scheduled checkpoint in full. If it fails and more checks remain, the initial order sorts increasing true-class margins from that checkpoint, with stable ties. No previous training start is required. Fix this order at the beginning of screening. Buy consecutive chunks until the cumulative number of observed errors reaches $K$ or the panel ends. A candidate success requires the whole panel. On failure take exactly the first $K$ errors in the current order as the witness set. Move these items to the front in their existing relative order. Preserve the relative order of every other item, including any additional errors seen in the last chunk. A fixed-order control keeps the initial order instead. Both can fit their own chunk boundaries.

**Partition invariance.** Suppose the trajectory is passive and each current prediction is invariant to batch size and order. Conditional on the trajectory and initial order, every increasing partition ending at $N$ gives the same sequence of witness sets, permutations and first-hit decisions. This includes partitions that depend on observations made so far.

**Proof.** At a fixed checkpoint and order, let $R$ be the one-based position of the $K$th error, setting $R=N$ on a pass. A failure at the last item also has $R=N$. A partial rejection before $R$ is impossible. At the first purchased length at least $R$ on a failure, exactly the same first $K$ errors are available under every partition. Their stable promotion gives the same permutation for the next checkpoint. A pass requires all $N$ items and ends the start. Induct from the common initial state. This proves both the invariance and zero probability of missing a scheduled pass under the stated assumptions. $\square$

The restriction to the first $K$ matters. For example, with $K=1$ and errors at positions two and four, promoting every observed error after a two-item first look would produce a different order than after a four-item look. The one-item witness gives the same order in both cases. No argument here protects hits omitted by changing the schedule itself.

## Pricing every fixed partition on the development paths

Use a single common sequence of cumulative lengths chosen before deployment. For each development check subject to screening, record $R$ by replaying its policy's order. Include all passes. Exclude any mandatory initial full check from this fit and charge it separately. With $m>0$ recorded ranks, define

$$
S(u)=\frac{1}{m}\sum_{j=1}^{m}\mathbf{1}\{R_j>u\}.
$$

For a prespecified edge from total length $u$ to $v$, let $t_{uv}$ be the tariff for the incremental chunk. Its mean contribution is $S(u)t_{uv}$ since that edge is taken exactly when $R>u$. Thus the minimum mean tariff satisfies

$$
D(0)=0,\qquad
D(v)=\min_{u<v}\{D(u)+S(u)t_{uv}\}.
$$

This is the shortest path on the increasing grid. The result is exact for the empirical price model regardless of temporal dependence. On the twelve-step grid with 1,024 items per step it covers all 2,048 subsets of the eleven interior lengths, including direct completion. The [implementation](partition.py) uses a measured price for $v-u$, computes exact sums for the supplied binary prices and breaks ties by fewer visits, then lexicographically earlier lengths.

Training, acquiring the initial order and a fixed cost per failed update do not change the minimizing partition within a given rule. They can differ between rules. Even with the same witness set, the actual price of scanning a chunk, packing data or updating an order can change with overshoot or memory layout. An unconditional price estimate can miss these effects. The recurrence neither minimizes over all history-dependent stopping decisions nor certifies measured time.

## A pathwise test of temporal locality

Let $W_1,\ldots,W_w$ be the most recent $w\ge1$ consecutive promoted sets, oldest first. Write $U$ for their union and $A$ for all errors at the next failing checkpoint. Then

$$
\begin{aligned}
R\le |U| &\quad\iff\quad |A\cap U|\ge K,\\
|U| &\le K+\sum_{j=2}^{w}(K-|W_j\cap W_{j-1}|).
\end{aligned}
$$

**Proof.** After these promotions, every item in $U$ precedes every item outside $U$. Indeed its most recent promotion moved it ahead of all items outside, and subsequent updates preserve this relation. Thus the first $|U|$ positions are precisely the union. Each new member after the first set is absent from the immediately preceding set, proving the inequality. $\square$

In particular, if the needed errors recur within this window and at most $d$ new witnesses enter at any transition in the window, inspecting through $K+(w-1)d$ items, clipped to $N$ and rounded up to a purchased length, suffices. Low turnover by itself does not imply recurrence. One replacement at the very last position can force full inspection. In general the order is lexicographic in reverse chronological witness indicators, members first, with the initial screening order breaking ties. This follows by successive stable binary sorts. When every promoted checkpoint has exactly $K$ errors these are also the true error indicators. For larger counts errors beyond the certificate can be unobserved.

## An information limit for a fresh random complement

Consider a separate one-transition experiment. A known set of $K$ old witnesses loses at most $d$ errors on a failing next checkpoint, with $0\le d\le\min(K,N-K)$. Current placements are otherwise arbitrary and fixed before the rule's private randomization. A rule must expose $K$ actual errors, paying one unit per distinct inspected item. It may interleave identities adaptively. Let $V_d$ be the minimum worst-case expected number of items needed for a certificate.

**Repair bound.** Inspecting the old set first and then drawing from a **fresh uniform** complement gives

$$
\begin{aligned}
U_d&=K+\frac{d(N-K+1)}{d+1},\\
U_d-\frac{d}{K-d+1}&\le V_d\le U_d .
\end{aligned}
$$

**Proof.** If $a\le d$ old witnesses are now correct, at least $a$ errors lie outside. Given $b\ge a$ outside errors, the mean position of the $a$th outside error in uniform order is $a(N-K+1)/(b+1)$, taken as zero when $a=0$. The $b+1$ gaps of nonerrors around the ordered error positions have equal means by symmetry, giving this formula. The largest charge occurs at $b=a=d$.

For the lower bound choose independent uniform placements of $K-d$ errors inside and $d$ outside. This distribution is supported on admissible failures. Exactly $K$ errors exist, so the rule must find every one of them. Conditional on the revealed bits, unseen positions within each set remain exchangeable. Equivalently, draw two hidden shuffled bit strings and reveal the next bit of the chosen string at each query. Interleaving cannot avoid revealing each string through its last error. Applying the same order-statistic formula to both strings gives the lower bound

$$
\frac{(K-d)(K+1)}{K-d+1}+\frac{d(N-K+1)}{d+1}.
$$

Every rule's worst-case expectation is at least this average. Subtraction yields the claim. $\square$

For $d<(K+1)/2$ the two bounds differ by less than one item. Yet a single lost witness can force an expected search of about half the complement. With no group information outside the old set, the cost of identifying a replacement can dominate the cost of rechecking the survivors. Rounding the fresh strategy's stopping rank to chunks of at most $b$ items adds at most $b-1$ items. The stable policy used in training does **not** redraw its complement. Its deterministic locality result applies directly. The random-complement upper bound requires fresh randomization and does not predict its speed.

## Relationship to earlier algorithms

In stochastic Boolean evaluation, the error certificate is a one-sided $K$-of-$N$ verification. Under independent bits with known costs and probabilities, [Gkenosis and colleagues, Lemma 2](https://arxiv.org/pdf/2111.08793#page=10) review the classical ordering by cost divided by probability for that side. [Tan, Xu and Nagarajan](https://optimization-online.org/wp-content/uploads/2024/06/sequential_batch_testing.pdf#page=1) address batched tests with setup fees for independent components, including thresholds. A threshold and a setup charge alone are established ideas.

The decisive position is also a covering time in [generalized minimum-sum set cover](https://arxiv.org/abs/2007.09172). Each failing checkpoint supplies a set of errors and a requirement to find $K$ members. [Fotakis and colleagues](https://arxiv.org/abs/2003.02161) study online reordering with first-member access and permutation movement costs. Here the full request set can remain hidden. The algorithm updates from the observed certificate alone, ignores overshoot, and prices chunks on correlated trajectories. The [earlier history controls](../cache/RELATED.md) instead used scores from other training starts. The [small exhaustive checks](test_partition.py) verify prefix invariance, the union property, all grid partitions on small instances and both order-statistic expressions. They establish no claim of priority for move-to-front or batch optimization.

## How much room is there for another ordering?

Fix the same set of post-anchor checks, including every terminal pass. For each of two rules compute the proportion of check ranks strictly above each interior cut, including zero as a possible starting position. Call these functions $S_F,S_M$. Suppose the same nonnegative edge tariffs are offered to both rules. A common partition is chosen for all checks of a rule. The two rules may choose different partitions, from the same family. Write $C_F,C_M$ for their optimal mean tariffs. Define

$$
\eta=\max_{u<N,\ S_F(u)>0}
\left(1-\frac{S_M(u)}{S_F(u)}\right).
$$

Then $C_M\ge(1-\eta)C_F$. Indeed $0\le\eta\le1$ since both proportions are one at zero. On each edge of any partition the expected payment for M is at least $1-\eta$ times that for F, even when the latter vanishes. Apply this to an optimizer for M, then minimize for F. The same proof permits a higher price for M on each edge. Adding equal nonnegative setup and training time preserves the inequality. With arbitrary edge prices the bound is sharp if every single split is allowed. For a maximizing interior cut, give the first edge zero price and its completion unit price. Make every other edge sufficiently expensive or remove it. In the zero-gain case allow direct completion alone.

This bound uses empirical ranks and a common tariff assumption. It cannot be applied directly to independently noisy training clocks, to a nonoptimal partition chosen for F, or to a policy that chooses later lengths from the observed bits. The [diagnostic](diagnose.py) evaluates the formula after the experiment. It uses all observed full paths through their first hit, reconstructs the unrounded ranks and checks the two minima at the same pilot prices. Its calculations do not change a timed policy.
