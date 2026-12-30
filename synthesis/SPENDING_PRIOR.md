# What does matching the whole error spending curve buy?

**The strongest claim is a simultaneous finite-population comparison at every candidate prefix.** Fix a uniform permutation of $N$ bits with $K$ successes. Only full validation can certify $K\ge T$. Given any randomized screen that can skip looks using earlier bits, let $a_j$ be its probability of rejection by prefix $n_j$ under $K=T$. A single lower-tail rule with randomized boundaries matches every $a_j$, increases or preserves cumulative rejection for every $K<T$, and decreases or preserves it for every $K>T$. Each comparison concerns rejection **by** a look. First rejection **at** an individual look can move in either direction.

## Closest precedents

[Tarima and Flournoy (2022), §3.1, Definitions 1–5 and Theorem 1(a)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9122302/) give the closest statistical statement. They establish sequential likelihood-ratio optimality under prescribed stage sizes and error allocation for independent exponential-family observations. Their stage levels condition on reaching each look. With rejection as the sole early exit, those levels are $(a_j-a_{j-1})/(1-a_{j-1})$ whenever the denominator is positive. Sampling without replacement introduces dependence and support that varies with the total. A proof comparing arbitrary histories must also handle different survivor distributions after earlier decisions.

[Karlin and Rubin (1956), Lemma 4, equations (5)–(6)](https://doi.org/10.1214/aoms/1177728259) already give the paired cumulative action inequalities about a change point, with boundary randomization, for a single observation under monotone likelihood ratios. Stanford hosts the [earlier technical report](https://stacks.stanford.edu/file/vs208mf0954/vs208mf0954_SOL-ONR-26.pdf). Optimizing each deadline separately could assign a later decision to a path already rejected. [Lan and DeMets (1983), p. 660](https://eclass.uoa.gr/modules/document/file.php/MATH301/PracticalSession3/Lan_DeMets_1983.pdf#page=3) construct sequential boundaries by assigning each increment of cumulative error to a first crossing. [Silva, Kulldorff and Yih (2020), §3, Theorem 1 and equation (33)](https://academic.oup.com/jrsssb/article/82/4/1141/7056022) allow a separate rejection coin at every eligible binomial count and solve a linear program minimizing expected time to signal at prescribed size and power.

The proof technique also has a close analogue. [Klump and Savov, Lemmas 4.2–4.3 and equations (6)–(7)](https://arxiv.org/pdf/2305.10967#page=13) compare the laws of survivors under barriers with prescribed first-passage probabilities. Their induction alternates order-preserving Markov transitions and quantile truncation under diffuseness assumptions. The binary setting requires splitting atoms and comparing across population totals.

[Kato and Nakagawa, §4.1](https://arxiv.org/pdf/2604.06116#page=6) and [Appendix B.2](https://arxiv.org/pdf/2604.06116#page=19) already provide the hypergeometric recursion, one-sided lower boundaries, worst-case control at the smallest unacceptable total and full fallback. [Kalman and Moscovich, problem (3) and equations (14)–(19)](https://arxiv.org/pdf/2606.15237#page=6) optimize randomized stopping for binary ensemble votes with worst-case disagreement constraints. Their early vote can decide either class. [Silva and Kulldorff (2015), Proposition 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4888780/) accelerate fixed group boundaries for nondecreasing counts by checking the next boundary earlier. Their pathwise construction preserves final rejection events. Here the comparator can skip looks based on outcomes and the replacement can change which paths reject.

## Proof audit

Extend every permutation past stopping. A policy committed to full verification simply never rejects early on that path. Under $T$, write $D_j(z)$ for the joint probability of rejection by look $j$ and current count $X_j\le z$. Write $B_j(z)$ for the same quantity before the current decision and $H_j(z)=P_T(X_j\le z)$. Filling from the lowest surviving counts gives

$$
D_j(z)=\min\{H_j(z), B_j(z)+a_j-a_{j-1}\}.
$$

Every comparator with this spending curve has the corresponding upper bound. The transition preserves order because one extra success in the current prefix removes just one success from the remaining permutation. Thus induction orders the entire rejected submeasure at $T$.

**A support check matters.** Conditional on the count, the prefix arrangement and independent policy coins have a common law across feasible totals. On the support of $T$, weight the ordered submeasures by the hypergeometric likelihood ratio. For $K<T$ this weight decreases. Reject every count below the support immediately, even when incremental spending is zero.

For $K>T$, an earlier rejection can later have $X_j>T$. Induct on all upper tails of the rejected submeasure under $K$. The increasing transition preserves their smaller values before the next decision. Above $T$ the replacement adds no new rejection. For cutoffs $z\le T$, add that outside mass to the supported tail, ordered by applying the increasing weight $1\{x\ge z\}P_K(X_j=x)/P_T(X_j=x)$ on the target support.

A further consequence is joint concavity of each deadline’s rejection probability as a function of the entire spending vector for $K<T$, and convexity for $K>T$. Mix two lower-tail rules before observing a bit and apply the comparison to their mixture. The mixture has the averaged spending vector and the averaged rejection probabilities, giving exactly the two inequalities. This concerns variation across designs, independent of how rapidly one design spends over time.

## Scope of the saving bound

Grant free access to every candidate count. Use a nondecreasing lower bound on total cost through rejection, capped at the direct full price, and assume every completion costs at least that price. Failure savings then have nonnegative, nonincreasing upper bounds, so summation by parts transfers the cumulative comparison. A fixed nonnegative miss penalty uses only final rejection probability. The replacement can require more paid reads. This establishes a ceiling in the relaxed model and gives no measured speedup or proof of priority.
