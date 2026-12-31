# How much ranking accuracy repays the cost of a cache?

We compare **expected total time divided by expected verified hits**, including cold starts, acquisition of the ranking and the cost of missing the first hit. Three results fit together. First, an envelope for the cheapest possible uniform adaptive screen accepts nonlinear prices for splitting the panel. Second, a sharp lower bound translates a single mean capture statistic into credit for early rejection. Third, a campaign inequality combines the two. The inequalities are sufficient for a speed claim **under the specified price bounds**. The numerical example is synthetic.

## Setting and obligations

A training start has a passive trajectory of scheduled model checkpoints. Neither evaluating the model nor drawing a permutation changes its subsequent predictions. At each checkpoint a panel of $N$ items passes with at most $E$ errors. Let $k$ be the actual number of errors. A screen can reject early but must finish the panel to report success. The probability of rejection on each passing pattern is at most $\alpha$, conditional on each choice of first prefix. There is no free look. The comparison uses the same schedule of validation opportunities. A changed start time or optional skipping of whole checkpoints requires a separate comparison.

Freeze a group and rule from earlier starts. For later starts, draw a fresh uniform permutation of the complement independent of the cache and the passive trajectories. The permutation may be reused across the campaign. A controller may choose jumps, rejection and completion from the observed bits of the current panel and independent coins. It must not change its rule using earlier checks correlated with this permutation. This restriction also applies to the uniform competitors, which see only correctness bits of a uniformly shuffled panel. They may choose different prespecified rules at different updates. The bounds below even give them the best per-count comparison among admissible rules. That relaxation does not supply the count as an observation.

Condition on the cache and any common warm-up record only when each comparator's order is still uniform given that information and its passive trajectory. One may redraw the order after warm-up. Alternatively, evaluate a prespecified uniform policy unconditionally over the entire campaign if it never changes in response to the earlier records. Conditioning on results collected with a reused permutation can destroy uniformity. The empirical comparison below uses recorded charges for Uniform, which reuses its order, without asserting this conditional floor for that implementation.

For a valid conditioning choice, let $X$ describe a later trajectory through the first scheduled pass or horizon. Write $H(X)$ for the indicator of a pass and $p=\mathbb E H$. The first scheduled pass is fixed independently of the fresh permutation. All preceding failures require another training block or the end of the budget. The chance of missing this pass is at most $\alpha$ even with order reuse, so the probability of eventual verified success lies in $[(1-\alpha)p,p]$. This is marginal protection of the first hit. Shared permutations do not give independent outcomes across starts.

## A price floor for any uniform adaptive policy

Use a finite ordered set of possible prefix lengths, including $N$ for completion. For one checkpoint let $t^-_{uv}\ge0$ lower-bound the incremental cost of processing items $u+1,\ldots,v$ after a read at $u$, starting at zero. Costs may include launch, synchronization and data movement. Use bounds valid on all relevant paths, or conditional mean bounds given the trajectory $X$, policy, first length and decision to take the edge. The same conditioning applies to upper prices below. A tariff pooled over policies, trajectories or decisions need not suffice.

Fix a first index $i<N$. Let $d_i(j)$ be the least sum of edge prices over increasing paths from zero through first index $i$ to $j$, with $d_i(i)=t^-_{0i}$. The graph may freely allow more visits than the implementation. For $i\le j<N$ set

$$
w_i(j)=\max_{j\le v<N}[d_i(N)-d_i(v)]_+ .
$$

At a failure count $k>E$ define $s_j(k)$ as the power at $k$ of the randomized upper-tail hypergeometric test of level $\alpha$ at $E$, sampling $j$ items from $N$. Set $s_j(k)=\alpha$ for passing counts. Write $\Delta_i s_i(k)=s_i(k)$ and thereafter let $\Delta_i s_j(k)$ be the increase from the preceding available length.

**Uniform floor.** The expected checkpoint cost for any such uniform rule at count $k$ is at least

$$
L(k)=\min\left\{t^-_{0N},\ \min_i
\left[d_i(N)-\sum_{i\le j<N}w_i(j)\Delta_i s_j(k)\right]\right\}.
$$

**Proof.** A path completing at $N$ costs at least $d_i(N)$ in the lower-price graph. A rejection at $j$ can reduce that cost by at most $w_i(j)$. For each $j$, simulate the actual decisions up to $j$ from a uniform prefix of length $j$, stopping the simulation if the next request goes beyond it. This test has size at most $\alpha$ at $E$. By the likelihood-ratio order in the [uniform panel proof](../PANELS.md), its rejection probability at $k>E$ is at most $s_j(k)$. At passing counts even erroneous rejections receive the full benefit of the cap in this lower bound. The cumulative probabilities are thus bounded by $s_j(k)$, and $w_i$ is nonincreasing. Summation by parts gives the displayed bound before minimizing. Average over first choices and include direct validation. $\square$

The suffix maximum permits a later chunk to be cheaper than an earlier one. This construction bounds time at given prices, whereas the [critical-price calculation](../priority/PRICES.md) bounds a ratio of image work to paid reads. For $N=12,288$ the graph can use 1,024-item increments and any number of visits. That comparison covers up to three visits on this grid. A claim about every integer prefix needs lower prices at those additional lengths.

**Other rankings.** The same floor applies to any prespecified competing group of size $A'$ followed by a uniform complement. Require a first prefix of at least $A'$ and a cap for each fixed passing pattern, conditional on that first length. Fix the group's observed correctness vector with $c'$ errors. For $c'\le E$ evaluate the power cap on the complement with population $N-A'$, allowance $\min(N-A',E-c')$, actual errors $k-c'$ and draws $j-A'$. At a passing total use $\alpha$. If $c'>E$, use one as the cap because passing is impossible. Use the original **total** lengths for prices, including the group. Indeed every permitted passing completion of the fixed group still has the risk protection, so the earlier prefix simulation applies on the complement. Average this bound using the competitor's group counts on the same passive paths. Separate bounds for alternative fixed groups can therefore accompany the uniform bound. No one of these bounds covers arbitrary adaptive choices of item identity.

## A sharp conversion from captured errors to saved work

Let the group contain $A$ items and $c$ of the $k$ errors, with

$$
\max(0,k-N+A)\le c\le\min(k,A).
$$

Take all group items and $b$ uniform complement items in one read. If $c>E$, reject. Otherwise use a level-$\alpha$ upper error tail with population $N-A$, null errors $\min(N-A,E-c)$, sample size $b$ and actual errors $k-c$. Write $\pi_k(c)$ for this test's rejection probability on failure, using the actual deterministic or randomized cutoff. Stochastic ordering protects every fixed passing pattern.

Suppose that the prefix and suffix costs are at most $P$ and $S$. The expected cost on failure is at most $P+S-r_k(c)$, where $r_k(c)=S\pi_k(c)$. Here $S$ is an upper bound used for both terms, since the actual bound is $P+(1-\pi_k(c))S$. On passes charge $P+S$ regardless of mistakes. The proof works without change for a multistage ranked rule. Choose a baseline charge $B$ and a curve $r_k(c)$ such that conditional expected cost on failure is bounded by $B-r_k(c)$ and cost on passes by $B$. For at most three looks the curve can be computed by enumerating the successive hypergeometric counts and charging each actual chunk, including the completion suffix. A rule using more than counts needs a uniform bound over patterns, or an expanded state.

Let $\mu_k$ be the expected number of failing checkpoints of count $k$ per start through the first scheduled hit or horizon. Use separate strata for different actions or prices, for instance $(k,\mathrm{step})$. Let $M$ be a **lower** bound on the expected total of $c$ over those failures. Equivalently, a pooled captured-error fraction of at least $\rho$ gives $M=\rho\sum_{k>E}k\mu_k$. Do not average per-check fractions without weighting by the error count.

**Capture theorem.** Given only $\mu_k$, the support of $c$ and the feasible lower bound $M$, the largest universally valid lower bound on the expected total credit per start is

$$
V(M)=\max_{\lambda\ge0}\left\{
\lambda M+\sum_k\mu_k\min_c[r_k(c)-\lambda c]\right\}.
$$

It is nondecreasing, convex and piecewise linear in $M$, including when individual rejection powers are not monotone. No assumptions on independence between checks within a start are needed.

**Proof.** For each stratum the unknown mean pair of captured count and credit lies in the convex hull of $(c,r_k(c))$. Multiply each hull by $\mu_k$ and sum them. The lowest ordinate of this polygon at abscissa at least $M$ is the desired minimum. Its supporting lines of slope $\lambda\ge0$ give the stated dual expression. More explicitly, start at each leftmost point, then merge the lower-hull segments by increasing slope. Use all negative slopes and enough remaining segments to reach $M$ if necessary. Equal slopes can be filled in stratum order. This constructs an attaining allocation with at most one stratum mixing between two counts. The last used nonnegative slope supports the boundary point, or use zero if the constraint is slack. Any feasible pair $(k,c)$ is realized by putting $c$ errors in the group and $k-c$ outside it. The attaining mixtures may be assigned at each occurrence of the stratum without changing total counts or the first-hit trajectory. Sharpness concerns the stated information about error placements. Additional restrictions from a trained model can narrow this ambiguity set. $\square$

The lower hull prevents an unjustified substitution of mean capture into the rejection curve. For prioritizing rare correct examples use $A-c$ in the constraint and in the dual in place of $c$, leaving the actual error test unchanged.

**Zero-miss corollary.** Consider two rules with the same prefix and suffix prices. The first rejects only if the observed error count already exceeds $E$. The second also permits other rejections subject to the risk cap. Write $r^0_k(c)\le r^\alpha_k(c)$ for their credits and $V_0,V_\alpha$ for their respective guarantees. Then $V_0(M)=V_\alpha(M)$ exactly when some minimizing allocation for the first rule uses only pairs $(k,c)$ with equal credits.

**Proof.** Such an allocation attains $V_0$ under both rules, and the second rule's credit is pointwise at least the first's. Conversely, if the minima agree, any allocation attaining $V_\alpha$ must also attain $V_0$. Its average credit difference vanishes. All differences are nonnegative, so each occupied pair has zero difference. $\square$

## Repayment including training, missed hits and warm-up

Let $D$ be expected training and setup cost through the reference endpoint plus the sum of baseline charges $B$ for the ranked rule, using upper prices throughout. Let $F(X)$ bound the cost of any continuation after missing the first pass. Let $U$ be a lower bound on training and setup through the same endpoint plus the sum of uniform floors, averaged over starts. Use valid arm-specific bounds even when the update counts coincide. Then

$$
R=D-V(M)+\alpha\mathbb E[H F]
$$

upper-bounds expected ranked time per later start. The continuation term uses a bound conditional on $X$ and on a miss. The uniform lower bound ignores continuation time. The bounds compare real time only to the extent that actual costs satisfy the price assumptions.

For $J$ later starts, let $K$ upper-bound one-time acquisition, sorting, packing and any extra pilot cost. Count each cost exactly once. Denote by $C_R,C_U$ upper and lower cost bounds for the counted warm-up starts and by $h_R,h_U$ a lower and upper bound for their expected verified hits, respectively. Conditional on observed common warm-ups these may be exact. For two scored starts producing the cache, include both clocks, even if only one succeeds. If neither succeeds, a prespecified full or uniform fallback is needed and no group advantage is inferred.

For target reduction $0\le\tau<1$, a sufficient condition to beat every uniform control by more than $\tau$ in the ratio of expectations is

$$
\frac{C_R+K+JR}{h_R+(1-\alpha)Jp}
<
(1-\tau)\frac{C_U+JU}{h_U+Jp}.
$$

Both denominators must be positive. For a common warm-up hit count, put $\beta=(1-\tau)(1-\alpha)$. Since the ranked denominator is at least $1-\alpha$ times its counterpart, a simpler sufficient condition is

$$
J\left[V(M)-D-\alpha\mathbb E[H F]+\beta U\right]>C_R+K-\beta C_U .
$$

This gives an explicit minimum campaign size for this test when the bracket is positive, or a minimum required capture by inverting the piecewise-linear lower hull. A failed sufficient test is inconclusive. These ratios condition on the warm-up used for the comparison. They are not the expected value of a realized ratio with a possibly zero hit count. For different warm-ups, use the first display with valid arm-specific bounds or aggregate unconditional numerator and denominator bounds before division.

If the ranked rule has a smaller miss cap $\alpha_R$, use that cap in its continuation term, denominator and $\beta$. Keep $\alpha$ in the uniform floor. In particular, a zero-miss ranked rule with a common warm-up hit count satisfies the target whenever

$$
J[V_0(M)-D+(1-\tau)U]>C_R+K-(1-\tau)C_U.
$$

Under the corollary's equality condition and identical baseline charges, this removes the missed-hit penalties while retaining the guaranteed credit. The actual time ranking of the two rules can still depend on error placements.

## Held-out calibration and shift

A finite start-level guarantee avoids estimating a separate histogram for every $k$. For a fixed slope $\lambda$ use each complete failing checkpoint's observed credit lower bound

$$
\ell_\lambda(k,c)=\lambda c+\min_z[r_k(z)-\lambda z].
$$

On each independent calibration start form $Z_\lambda$ as the ranked baseline cost minus the sum of these lower credits, plus $\alpha_R H F$, minus $\beta$ times the uniform lower cost. Here $\beta=(1-\tau)(1-\alpha_R)$, with $\alpha_R=\alpha$ by default. Condition on a separately learned cache. With $m$ independent identically distributed complete calibration trajectories, take a prespecified finite menu of $d$ policy, price and slope choices. For each candidate, fix in advance a single interval of width $W_\lambda$ containing $Z_\lambda$ on both the calibration and target supports. Then with probability at least $1-\delta$, simultaneously,

$$
\mathbb E_{\rm target} Z_\lambda
\le \overline Z_\lambda+
W_\lambda\left(\sqrt{\frac{\ln(d/\delta)}{2m}}+\gamma\right)+\eta_\lambda .
$$

This follows from the one-sided Hoeffding inequality and a union bound, then total variation shift at most $\gamma$ on complete trajectories and an additive bound $\eta_\lambda$ on any remaining upward change in the expected cost gap. For example widen every price interval in advance to absorb known tariff drift. The target law and price bounds must be justified separately. A bound on the count distribution alone does not control a shift of errors between the group and complement. For a common warm-up, multiply the upper bound by $J$ and add $C_R+K-\beta C_U$. A strictly negative result certifies the target under these assumptions. Otherwise abstain. Do not use the realized maximum as a deterministic range bound or count checkpoints as independent starts.

## Small exact example

Use $N=40$, $E=10$, $\alpha=0.01$, one unit per scored item and one per chunk. Each start spends 50 units on training and checks two panels with 12 errors, two with 14, then one with 10 at the horizon. No continuation is possible. The ranked policy takes a group of 10 and a uniform sample of 12 more, then completes if necessary. It uses the largest deterministic upper tail of size at most 1%. Uniform competitors may randomize and choose any integer prefix. The 10-item group alone can never certify failure.

The [rational example](quality.py) gives $U\approx217.13534$. Assume a mean capture of at least 39 of the 52 errors on failures. Then $V_\alpha(39)=32072/609$. One worst case has group counts 9 and 10 for the 12-error panels and 10 on both 14-error panels. Hence $R=126268/609$ and $\beta U-R$ exceeds 1.178 at $\tau=0.03$. Take two common full warm-ups costing 510 in total with two hits, and five additional units for ranking.

**Removing misses.** Replace the deterministic tail by rejection only on observing at least 11 errors. For each $k$ in $\{12,14\}$ enumerate the 11 group counts. With $a=5814/1015$, the zero-miss credits satisfy

$$
r^0_k(c)\ge r^0_k(10)-a(10-c).
$$

Equality holds at 9 and 10 for $k=12$ and at 10 for $k=14$. At these points the original rule has the same credits. The values at 10 are $1786/145$ and $10279/609$, respectively. For $38\le M\le40$ keep both 14-error panels at 10. On each 12-error panel use 9 with probability $(40-M)/2$ and 10 otherwise. This allocation attains the summed lower bound. The corollary gives

$$
V_0(M)=V_\alpha(M)=\frac{177802}{3045}-a(40-M).
$$

**Table 1.** Minimum number of later starts $J$ satisfying the simpler sufficient test. The last two columns bound time per expected hit, including the two warm-ups and the cost of acquiring the ranking. Each row compares against the same class of uniform policies at 1% risk. Values are rounded to three decimals.

| $M$ | Ranked cap | $J$ | Ranked upper | Uniform lower |
|---|---|---|---|---|
| 39 | 1% | 22 | 213.474 | 220.291 |
| 39 | 0 | 7 | 218.484 | 225.550 |
| 39.6 | 1% | 6 | 218.942 | 226.602 |
| 39.6 | 0 | 4 | 221.767 | 229.757 |

At $M=39.6$ both rules guarantee $122018/2175$ units of credit per later start. The smaller campaign sizes follow from certifying every scheduled hit. They measure the strength of this sufficient test. The examples assume exact synthetic prices and unusually high capture. They do not establish capture, wall-clock savings or superiority over other rankings on a device.

Run the small [tests](test_quality.py) from the repository root using `python -B -m unittest discover -s synthesis/cache -p test_quality.py`. They check exact hypergeometric power, nonlinear path prices, the hull dual and repayment.
