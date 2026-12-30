# Reusing a finite number of validation permutations

**Question.** There are $T$ scheduled checkpoint times and space to cache $B$ independent random orderings of the same validation panel. How should those orderings be assigned to times to minimize the worst-case chance of missing **all** qualifying checkpoints? This differs from missing the very first hit or minimizing expected time. The result below concerns the assignment model only. No claim of priority is made.

[Screen model](SCREEN.md) · [Exact risk curve](cache_risk.py) · [Exhaustive checks](test_cache_risk.py)

## Model and sharp conditional bound

Fix a potential training trajectory and its binary correctness vectors on one fixed panel. A checkpoint qualifies if its full count reaches the target. The reference checks all scheduled times until the first success. At each time the screened procedure uses the assigned ordering and the same prespecified screen. It never declares success without verification. Screening has no other effect on future training or checks. A trajectory can have any pattern of qualifications, including losses after hits.

Draw $B$ independent uniform permutations with replacement. Choose the entire assignment $A$ of times to slots independently of the permutations and the trajectory. Let $p$ be the exact probability of rejecting a checkpoint at the full-panel threshold. The [monotone coupling](SCREEN.md) makes this the largest rejection probability for any qualifying checkpoint. If only a risk budget is known, it can replace $p$ for an upper bound. Attainment requires an attainable $p$.

For a fixed set $Q$ of $q$ qualifying times write $L_A(Q)$ for the number of distinct slots they use. Define a potential rejection at every scheduled qualifying time, even if an earlier verified hit would end training. Then

$$
\Pr(\text{all times in }Q\text{ rejected}\mid A,\text{trajectory})
\le p^{L_A(Q)}.
$$

Within a slot the intersection of its required rejections has probability at most $p$, since it is contained in any one of them. Distinct slots depend on independent permutations. Multiplying gives the bound. To attain it in the unrestricted binary model, give all qualifying times the **same set of exactly** $k$ correct images. All rejections within a slot are then identical events. This single construction attains the bound simultaneously for every subset of these times, including after averaging over the random assignment. Feasibility in a particular learned network is a separate question. For $Q$ equal to the full set of qualifying times, all rejections mean the run loses a success. For $q=0$ the empty intersection has probability one and there is no success to lose.

## A single minimax assignment works for every q

Assign each slot either $\lfloor T/B\rfloor$ or $\lceil T/B\rceil$ times, with counts summing to $T$. Uniformly shuffle the resulting list across the $T$ time labels. Denote its counts by $n_b^*$. For each $q=1,\ldots,T$ the minimax all-miss probability over **all probability laws on assignments** and worst-case fixed $q$-sets and correctness vectors is

$$
g_q=\frac{[x^q]\prod_{b=1}^B\{1-p+p(1+x)^{n_b^*}\}}{\binom Tq}.
$$

**Lower bound.** Consider a fixed assignment with counts $n_b$. Average $p^{L_A(Q)}$ over the uniform $q$-subset. Selecting zero times in a slot contributes 1. Selecting $j>0$ times contributes $p\binom{n_b}j x^j$. Multiplication gives the displayed coefficient formula for these counts. The worst fixed subset for a randomized assignment must have risk at least the average over subsets, since the common boundary construction attains the bound for each choice.

To minimize this average, let $f_a=1-p+p(1+x)^a$. For $a\ge b+2$,

$$
f_af_b-f_{a-1}f_{b+1}
=p(1-p)x\big((1+x)^{a-1}-(1+x)^b\big).
$$

Every coefficient is nonnegative. So is each coefficient of every other factor. Repeatedly moving one assignment from a larger load to a smaller one reaches balanced counts and never increases any coefficient. Averaging over a random assignment cannot lower any coefficient below that balanced minimum.

**Attainment.** The uniform shuffle gives every fixed $q$-set the same risk envelope as a uniform subset of the balanced list. The common boundary construction attains it. This proves simultaneous minimaxity, without requiring knowledge of $q$ or assuming monotone training.

### Conditioning matters

- The bound $g_q$ applies conditional on any sampled qualification times and trajectory independent of both the slot shuffle and the permutations. Their sampling law need not be uniform. If one optimizes *average* risk under a known, nonuniform sampling law, minimaxity does not imply optimality for that law.
- Given the actual assignment the sharp bound is $p^{L_A(Q)}$. A pair sharing a slot can have risk $p$ even when $g_2<p$. Choosing times after seeing the shuffle or adapting them to screening outcomes changes the problem. With one slot and identical hit sets, the next rejection is certain given an earlier rejection of positive probability.
- If the design knows the qualifying set before assigning slots, it can spread that set across $\min(q,B)$ distinct slots, attaining the smaller or equal envelope $p^{\min(q,B)}$.

## Weighted prefix results and limits

Let $S_1,\ldots,S_r$ be fixed subsets of time labels, and $w_i\ge0$. An adversary may relabel them by any common permutation $\sigma$ before the assignment is drawn. For the expected weighted sum of all-miss indicators on the sets $\sigma S_i$, the minimax value is

$$
\sum_i w_i g_{|S_i|},\qquad g_0=1.
$$

Indeed, a uniform random relabeling makes each marginal set uniform at its own size. The previous lower bound applies termwise, with identical boundary hits attaining all intersections simultaneously. Nonnegativity preserves the inequality. The uniform balanced assignment attains the resulting bound for every fixed relabeling. This includes nested prefixes of an **arbitrary ordered list of distinct labels**. The result also holds if a prior chooses $q$ and the objective is a nonnegative mixture of worst-case risks at each $q$.

**Chronological qualifying prefixes are different.** Take $T=4$, $B=3$, $q=3$, $0<p<1$. Sum the three probabilities of missing the first one, first two and all three qualifying times, in chronological order. Under the uniform balanced shuffle the worst-case value is

$$
p+\frac{p+5p^2}{6}+\frac{p^2+p^3}{2}.
$$

Instead assign distinct slots to the first three times and pick the fourth slot independently and uniformly. The first two qualifying times always have distinct slots. If the fourth time qualifies, the first three qualifying times occupy two slots with probability $2/3$ and three otherwise. Without the fourth time they occupy three slots. The worst-case sum is therefore $p+p^2+(2p^2+p^3)/3$, strictly smaller by $p(1-p)^2/6$. Thus even equal positive prefix weights can defeat the claimed extension. Uniform relabeling need not preserve chronological prefixes.

**Calendar prefixes also admit a counterexample.** In the same setting sum, over $t=1,2,3,4$, the probability of no verified hit by $t$. A uniform balanced shuffle has worst-case value $1+p+g_2+g_3$ when the last three times qualify. With deterministic slots $(1,2,3,1)$ the four possible sums, for qualifying sets 123, 124, 134 and 234 respectively, are

$$
p+p^2+2p^3,\quad p+3p^2,\quad 2p+2p^2,\quad 1+p+p^2+p^3.
$$

The last is largest for $0<p<1$ and strictly smaller than the balanced-shuffle worst case. These sums are the sharp worst values over correctness vectors for each time set. The terminal all-miss theorem alone cannot establish optimal expected stopping time or a practical speed advantage.

## Example envelopes for sixteen checks

These numbers use $p=1/100$ as a budget. They are rounded illustrations. Running `python -B cache_risk.py` prints the exact rational values for every $q$.

| Qualifying times | 1 slot | 2 slots | 4 slots | 8 slots | 16 slots |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| 2 | 0.01 | 0.00472 | 0.00208 | 0.00076 | 0.0001 |
| 3 | 0.01 | 0.00208 | 0.0003376 | 0.0000208 | 0.000001 |
| 4 | 0.01 | 0.00086154 | 0.00004503 | 0.0000019138 | 1e-8 |
| 8 | 0.01 | 0.00010154 | 2.08e-7 | 7.232e-11 | 1e-16 |
| 16 | 0.01 | 0.0001 | 1e-8 | 1e-16 | 1e-32 |

The first-hit mismatch bound stays at $p$ for every cache size. A larger cache can improve the worst-case probability of losing an entire run with repeated qualifying checkpoints. Memory use, setup time and the number of actual repeated opportunities determine whether this trade is useful.
