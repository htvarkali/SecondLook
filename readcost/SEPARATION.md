# What is the value of choosing the second read?

A schedule may decide to reject, finish or continue based on the predictions observed so far. We compare two classes. The first can choose its next observation length using those predictions. The second must choose its **first two possible proper prefix lengths before seeing predictions**. If it reaches the second prefix it regains full freedom. Any fixed subset of the grid belongs to the second class as long as it cannot skip individual scheduled reads based on the outcomes. Independent mixtures over subsets and stopping rules are included.

## A strict example

Take eight images, passing threshold seven, proper prefix lengths 2, 3 and 4, read fee one, miss penalty 100. In the design distribution the panel has two correct predictions with probability $10/11$ and seven otherwise. The following policy never rejects a passing total, including eight.

* Inspect two. Reject if both are wrong. After one correct inspect a third, after two correct jump to four.
* At three reject for at most one correct, continue to four for two correct, otherwise finish.
* At four reject for at most two correct, otherwise finish.

When $K=2$, among the 28 placements of the correct predictions, 15 stop at two, 10 stop at three, two reach four via three, and one jumps directly from two to four. Their net values are 6, 4, 2 and 3. When $K=7$, two of eight placements of the one error cause three partial reads and the remaining six cause two. Every one of these paths finishes on the full panel. The mean is

$$
\frac{10}{11}\frac{15\cdot 6+10\cdot 4+2\cdot 2+3}{28}
-\frac{1}{11}\frac{2\cdot 3+6\cdot 2}{8}
=\frac{1307}{308}.
$$

Even dropping every risk constraint, the best committed pair is (3,4), worth $2603/616$. The strict separation is $1/56$ per check. [The exhaustive test](test_commitment.py) compares every pair with an independent recursion over full binary words, paying the cost of every read after the first. This example does not need an active risk constraint. The cap in [CAP.md](CAP.md) admits the displayed policy.

## A family for every panel size at least eight

**Proposition.** There are instances for every $N\ge8$ in which choosing the second length improves net value by exactly $(1+1/N)/(\binom N2+1)$ over the best committed policy, at any risk budget. This is an existence result. The constructed prior and penalty depend on $N$ and the guaranteed gap shrinks.

Take $T=N-1$, grid $(2,3,4)$, $h=1$ and $R=N^4$. Give every placement of two correct bits weight one, and every placement of one wrong bit weight $1/N$. Normalize by $\binom N2+1$. Use the same adaptive rule as in the eight-image example. It rejects only upon seeing two errors, so its risk is zero for every passing count.

Drop all risk constraints on the comparator. A particular observed prefix compatible with a passing placement has passing weight at least $1/N$. Rejecting it incurs at least $N^3$ in weighted penalty, exceeding even the entire possible failure benefit $N\binom N2$. This comparison holds after fixing the random tape, with past fees sunk. A prefix showing two errors can be rejected immediately. At an ambiguous prefix of length two or three, when four is available, continuing directly to four dominates finishing. It separates both types perfectly, saves $N-4$ on at least one failure and costs one read on each compatible placement, with total passing weight at most one. The same reasoning makes the initial direct full check inferior to a single look at four.

Work in unnormalized units. Suppose the first look is at two.

* After 11, going to three instead of four costs an extra read on the unique failure placement and on the passing placement with its error third. On other passing placements the third bit permits immediate full completion. The loss is $1+1/N$. With three as the next allowed length, this route still beats finishing at two by $(N-5)-(N-1)/N>0$.
* After 01 or 10, for **each** string, going to three saves one image on $N-3$ failure placements. It costs an extra read on one failure placement and one passing placement of weight $1/N$. The net gain is $N-4-1/N$.
* After 00 both may reject. Prescribing three therefore loses $1+1/N$ units. Prescribing four loses $2(N-4-1/N)$ units, which is more. Omitting it cannot help, because immediate completion remains available with either prescription.

Now suppose the first look is at three. We may give the comparator the option of a fourth observation and assume optimal stopping. In particular it must proceed to four on exactly two correct at three, by the dominance argument above. The $\binom{N-2}{2}$ failures beginning with 00 each give the adaptive rule at least one extra saved image. On every other failure the rule rejects no later than the first possible rejection by this comparator, since the only remaining cases can first show two errors at three or four. On the $2(N-2)$ failures starting with 01 or 10 the rule pays one more fee. On the single failure starting with 11 the rule takes two partial reads, just as the comparator does. On a passing path with the error third the two policies also use equal numbers of reads. Each other passing path costs the adaptive rule one extra read. The net difference is

$$
\binom{N-2}{2}-2(N-2)-(N-1)/N\ge2+1/N.
$$

With the first look at four the rule gains two on each 00 failure and pays at most two more fees on every remaining placement. The difference is at least $2[\binom{N-2}{2}-2(N-2)-2]\ge2$. These cases exhaust all possible first lengths. Direct completion is dominated as shown above. Thus the strongest committed policy uses the order 2, 3, 4 with optimal early stopping. This policy too has no false rejections, so it attains the committed bound for every risk budget. Averaging over a random tape cannot improve the optimum. Normalizing gives the claim. The [regression check](test_commitment.py) verifies the construction by exact arithmetic for $N=8,\ldots,32$.

## Proof of the upper bound

Use the [model, weights and recursion](CAP.md). Fix a nonnegative price $\lambda$ for rejecting at $K=T$. Write $D_\lambda(n,x)$ for the rejection value with the price included. Write $J_m V$ for the value of jumping to $m$ and then using $V$, including the fee. Compute the unrestricted value $V_\lambda$ for every suffix. For a predetermined first pair $n<m$, at the first prefix the maximum is

$$
A_{n,m}(x)=\max\{0,D_\lambda(n,x),J_m V_\lambda(n,x)\}.
$$

Use only the first two actions for a single prefix. Rejection can use any count. For $x\ge T$ the gain over finishing is at most zero since $R\ge h$. The penalized value at the root is

$$
C_{n,m}=-h+\sum_x {n\choose x} A_{n,m}(x).
$$

Direct completion at the root has value zero. The upper bound is $\lambda\alpha+\max\{0,\max C_{n,m}\}$ with single-prefix values included. Indeed, conditioning on the independent random tape fixes the first two possible lengths. Each conditional penalized value is bounded by that maximum, as is their average. Only the **average** target risk must be at most $\alpha$. This is why mixing schedules or assigning unequal risk budgets to them cannot evade the bound. Choosing the second length after inspecting the first prefix falls outside this comparison.

## Application to the two development distributions

For eleven lengths there are 55 possible pairs, eleven single lengths and immediate completion. [commitment.py](commitment.py) checks all 67 choices per task in integer arithmetic. We use the same rational multiplier as the unrestricted [certificate](cert.json), a 1% error budget, a fee of 250 and a penalty of 6,000. Only the lower bound must come from a feasible policy. The upper bound even allows arbitrary rejection sets without the sufficient cap. See [exact values](commitment.json).

| Development distribution | Feasible adaptive value | Committed upper bound | Guaranteed difference, rounded down |
|---|---:|---:|---:|
| Noisy CIFAR-100 | 1,090.1334 | 1,066.1822 | 23.9512 |
| Downsampled Tiny ImageNet | 1,193.0202 | 1,176.6959 | 16.3242 |

Units are image equivalents per validation check. The maximizing first pair in each relaxation is (2,560, 3,584). It need not be feasible. This result is conditional on two empirical histograms, the information set, grid and cost model. It implies no advantage on unseen counts or on elapsed time. It does not establish historical priority. The [2,048-mask comparison](COMPARISON.md) separately examines transfer of the original policy on reused evaluation paths.

## Relation to sequential design

[Jennison and Turnbull, pp. 15–16](https://people.bath.ac.uk/mascj/papers/adptv_theory.pdf#page=15) found small gains from choosing group sizes adaptively in their clinical-trial setting. One additional planned look often recovered a similar gain. Adaptive timing and its comparison to fixed group sizes are established ideas. Our question is narrower. We charge for reads, sample a finite population without replacement and bound all committed orders on a shared grid, even granting arbitrary later adaptation. Changing that grid or charging another fee can change the answer.
