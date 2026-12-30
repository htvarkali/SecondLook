# How much protection can a historical start time buy?

**Proposed extension for review.** In the [live experiment](FINDINGS.md), the late start had lower observed cost than the three-look screen in all four settings. Every paired interval for that comparison included zero. It never encountered a success earlier than the first historical hit in its setting. No future run is guaranteed to behave that way. Can we use cheap early screens to protect against unexpectedly fast starts while keeping most of the savings?

[Exact solver](rank_risk.py) · [Small-game checks](test_rank_risk.py) · [Other known results](RELATED.md)

## A rule that can be tested

Prespecify a table of screens indexed by checkpoint and rank. Use $m$ fully monitored calibration starts and a new start, for $n=m+1$ paths. The first full-panel hit $H$ takes values in $\{1,\ldots,T,\infty\}$, with infinity denoting failure through the horizon. The time grid, target, model generation process and table are fixed outside these paths. Let

$$
j(t)=1+\#\{i\text{ in calibration}:H_i\le t\}.
$$

At time $t$ use entry $(t,j(t))$. The rule needs only the calibration counts and current time. A screen can reject early. Every success requires full verification. All permutations and any random policy choice are independent of the paths and which path is held out. The full potential path is independent of monitoring. No training decisions other than stopping use these screen outcomes.

Write $p_{tj}$ for the actual probability of rejecting a threshold-count vector under that entry. For a monotone screen on a uniform permutation, this is the largest risk over qualifying vectors. All candidate screens in an entry share the same boundary vector as a maximizer. Full checking has zero error and skipping an entire check has error one. Mixtures average their risks. We bound the probability of missing the first hit, counting a never-hit path as zero loss. This is a marginal guarantee, including randomness in calibration. Permuting the calibration paths must leave the table lookup unchanged. It does not condition on the observed calibration set or on success.

## Exact certificate with ties

Allow arbitrary finite exchangeability of the $n$ paths. For the combined histogram let $k_t$ count paths whose first hit is exactly $t$ and $s_t$ count paths with first hits through $t$. The remaining $n-s_T$ never hit. The sharp worst-case risk in the unrestricted binary model is

$$
\max_{k_1+\cdots+k_T\le n}\ \frac1n\sum_{t:k_t>0} k_t p_{t,s_t},
\qquad k_t\in\mathbb Z_{\ge0}.
$$

**Proof.** Given the unordered paths, every labeled instance is equally likely to be held out. Removing one with first hit at $t$ leaves $s_t-1$ calibration hits by $t$, including ties. The entry it faces is therefore $(t,s_t)$. Earlier checks cannot trigger a false hit, so rejection at this entry is exactly the event of missing its first hit. Average the bounds over possible held-out labels. Conversely, choose a maximizing histogram, assign the target count at each finite first hit and failures at all other times, then permute the paths uniformly. This attains the bound simultaneously. A particular neural model or a narrower iid family need not attain it. Replacing actual risks by upper bounds gives a certificate only.

This argument specializes the augmented-multiset criterion in [Bai and Ramdas, Lemma 3.1](https://arxiv.org/pdf/2610.35821#page=9). Their [Appendix B.5](https://arxiv.org/pdf/2610.35821#page=31) already uses finite type counts to form constraints. Also see [conformal risk control, Theorem 1](https://arxiv.org/pdf/2208.02814#page=3). The histogram identity by itself is a direct application. The computational question is how to enforce every constraint as the grid grows.

Let $D_0(0)=0$ with every other initial state unreachable. For $0\le s\le n$,

$$
D_t(s)=\max_{0\le a\le s}\{D_{t-1}(a)+(s-a)p_{t,s}\}
$$

over reachable predecessors, with the increment defined as zero when $s=a$. The new block has $s-a$ tied first hits ending at rank $s$. Induction gives the unnormalized worst risk for every prefix. The answer is $\max_s D_T(s)/n$. This takes $O(Tn^2)$ arithmetic operations. Using ordinary untied rank averages can be unsafe. For two paths and one time, a row $(0,1)$ looks like a mean of one half, but two tied hits incur loss one.

## A bounded change in who gets evaluated

For sensitivity, condition on the unordered paths and allow the held-out label to have any probability vector with each coordinate at most $b=\Gamma/n$, $1\le\Gamma\le n$. The selection is independent of screen randomness given the paths. This models selection of a disproportionately difficult test path among the available paths. It gives no protection for arbitrary changes in data, code or hardware.

For a fixed multiset, the adversary computes an upper-tail average of losses with a fractional final observation when necessary. Sort the individual losses. Transferring weight to a larger loss weakly improves the adversary until $\lfloor1/b\rfloor$ labels have mass $b$ and, if needed, one label has the remainder $e=1-b\lfloor1/b\rfloor$. Equivalently maximize over all choices of those labels. Combine this maximization with the histogram recursion. Include the never block as a final zero-risk time and require all $n$ labels to be placed. Track cumulative labels, labels given mass $b$, and whether the remainder has been assigned. In a block of size $s-a$, using $d$ new capped labels and $u$ remainder labels adds

$$
(db+ue)p_{t,s},\qquad 0\le d+u\le s-a,\qquad u\in\{0,1\}.
$$

Use exactly the prescribed numbers of each by the final block. Every transition has a realizing assignment, and the same boundary construction attains the resulting optimum. The [implementation](rank_risk.py) returns a maximizing histogram and exact rational risk. A direct upper bound is $O(Tn^4)$ arithmetic operations with $O(n^2)$ working states per layer. Backtracking stores predecessors across layers.

For independent mixtures of a fixed screen menu, every edge increment is linear in the mixing probabilities. Replace each maximum with inequalities requiring the destination potential to be at least the origin potential plus the increment. Pin the source to zero and upper bound the terminal potential by the risk budget. Feasibility is equivalent to the risk constraint, since induction bounds every path from above and longest-path values provide feasible potentials. This is an application of the [dynamic-programming formulation of Martin, Rardin and Campbell](https://doi.org/10.1287/opre.38.1.127). It gives a polynomial-size linear program for any **fixed linear cost proxy**. A real stopping-time cost can depend on earlier decisions. The certificate alone does not make that objective linear or demonstrate a time saving.

## Why this might matter in practice

With at least two scheduled checkpoints and 16 calibration paths, skipping every check strictly before the first calibration hit has worst marginal risk $1/17$ under exchangeability, assuming at least two possible first-hit times. Only the unique first path can be missed. This bound is attainable. It exceeds a 1% target. Consider instead a screen with risk 9% at rank one and 0.5% at all subsequent ranks. At most one path can face rank one. A unique early hit and 16 later hits attain the following worst-case bounds if the listed risks are exact.

| Maximum weight multiplier | Worst first-hit miss probability |
|---:|---:|
| 1 | 1.00% |
| 1.5 | 1.25% |
| 2 | 1.50% |
| 17 | 9.00% |

The [internal review](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8216065198) found no mathematical counterexample and requested the timing qualification above. Literature priority remains open. These are hypothetical risk menus. They were never applied to the completed live trial. The old and new trials used different validation panels and cannot simply be declared exchangeable. Code that fits the table to the same calibration paths needs a separate argument. A meaningful prospective comparison would price independent calibration, lock a risk menu, and measure the extra early work against the saved late evaluations. Include the historical late rule, one fixed screen, frequent full checks and faster-training conditions. A failure to beat the late rule under a matched requirement would be an important negative finding.
