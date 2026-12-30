# From a small certificate to a search algorithm

**Priority update.** The randomized search value below is a unit-price application of [Lidbetter (2013), Theorem 2.11](https://doi.org/10.1137/120893938). See the [reduction and prior work](QUERIES.md) and the [additional cost of resuming a path](PREFIX.md). The scheduling question is which disclosures suffice together against every rival.

This is a proposed theoretical corollary of the [development-only disclosure argument](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8213070572). No change to the study, schedule, held-out analysis or timing criterion.

## The precise task

In the local-spacing regime of that argument, fix the first hits, grid and prices. Suppose every positive-deficit group has at least $k_t$ immediate failures among its $h_t$ paths at the next grid step. A search algorithm may request the actual binary status of one named post-hit cell at a time. Its output must be a **certificate of disclosed cells** proving that the support schedule B is optimal under every binary completion consistent with the output. The verifier is given the first hits and prices and may not take the existence of those failures on trust. If the goal were only to return a yes/no answer while assuming all the sufficient hypotheses, no search would be needed.

## Exact query costs under these conditions

For unit-cost cell access, the minimum certificate size, optimal deterministic worst-case number of queries, and optimal randomized worst-case **expected** queries respectively are

$$
\sum_t k_t, \qquad \sum_t h_t, \qquad
\sum_t \frac{k_t(h_t+1)}{k_t+1},
$$

where the sums are over the positive-deficit times. Randomized search must always return a valid certificate. Worst-case expected cost takes a fixed input before the algorithm's random draws.

**Upper bounds.** Inspect immediate outcomes without replacement until finding $k_t$ negatives in each group. The preceding proof supplies sufficiency. A deterministic traversal uses at most $h_t$ queries per group. Under a uniform random permutation, seeing more than the required number of available negatives can only help. With exactly $k_t$ negatives, the expected position of the last is $k_t(h_t+1)/(k_t+1)$. To see this, the $h_t-k_t$ other cells occupy $k_t+1$ gaps before, between and after the negatives. By symmetry the expected trailing gap is $(h_t-k_t)/(k_t+1)$.

**Lower bounds.** Restrict inputs to exactly $k_t$ negative cells in the immediate column of each group, with every other post-hit cell positive. Since positive disclosures cannot help and at least $k_t$ negatives from each group are necessary, every valid method must actually locate all of them. A deterministic adversary can hide the $k_t$ negatives in the final $k_t$ distinct immediate cells queried in each group. These answers are consistent with one fixed input. For randomized search take independent uniformly chosen $k_t$-subsets. Any fixed deterministic procedure, even interleaving groups, sees a uniform random ordering of the unseen marks within each group. Thus it must pay at least the sum of the expected last positions. Averaging this lower bound over internal random draws gives the same bound for some fixed input. The upper bounds match.

## What these numbers mean

| Fixed first-hit histogram | Group sizes | Minimum certificate | Deterministic worst case | Randomized worst-case expectation |
|---|---|---:|---:|---:|
| Letter | 5 | 2 | 5 | 4 |
| ISOLET | 5 and 4 | 4 | 9 | 22/3 |

Each group here requires two negatives. These are worst cases over compatible locations, **not measured training savings**. A nameable cell may require saving or regenerating a model state. The first-hit histogram itself costs work. If the failures are absent, the procedure can return inconclusive and another argument or a complete collection may be necessary. The result offers a concrete follow-up experiment comparing full-path collection with sparse continuation from stored states, including serialization, replay and unsuccessful searches.

## What is already known

[Diwan et al., STACS 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol364-stacs2026/html/LIPIcs.STACS.2026.32/LIPIcs.STACS.2026.32.html) study the cost of verifying a fixed optimum from partial information. [Megow and Schlöter](https://arxiv.org/abs/2211.01097) convert additive cost gaps into covering requirements. [Gupta and Manoj](https://arxiv.org/abs/2204.01224) study certification of monotone functions under a different oracle. [Gkenosis et al.](https://arxiv.org/abs/2111.08793) address stochastic Boolean evaluation and verification. In this setting monotonicity already explains the optimistic completion test. The candidate contribution concerns when locally necessary disclosures for a **ratio with transient hits** suffice together against every competing schedule. The random-order calculation alone is elementary. Priority and usefulness on larger tasks remain open.
