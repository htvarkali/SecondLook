# Statistical Limits and Computational Costs of Sequential Validation in Neural Network Training

*SecondLook · The break-even price of a partial validation check*

## Abstract

**Purpose.** A validation pass can end early when a checkpoint is unlikely to reach its target accuracy. Reading a partial result can also interrupt the accelerator. How large a price per read can a screen afford?

**Methods.** We compare nested tests at a fixed risk of discarding a passing checkpoint. We derive sharp worst-case break-even prices, specialize them to sampling without replacement and compute integer certificates for 12 archived count distributions. Five paired studies provide 1,680 training attempts on one Apple M1.

**Results.** A fixed list followed until rejection can profit only if a single look can, under conservative charges for errors. A rule allowed to complete early or skip looks has a larger sharp ceiling. At 1% risk and linear image cost, its critical price exceeds the single-look optimum by at most 1.1% on each archived distribution. In the last plain-network study, screening saved 14–18% of validation images while time per hit changed by less than 0.23%. A separate synthetic replay favored screening over a delayed full check on two residual workloads. The forecasts missed their three-point error target.

**Conclusion.** The critical price measures tolerance to overhead. It leaves room for appreciable savings from several cheap reads. Any claim about elapsed training time must also account for the comparison schedule, implementation and missed hits.

**Keywords:** sequential testing, model validation, observation costs, finite populations, early stopping

## 1. Introduction

Consider a training run whose first checkpoint above a target accuracy must be saved. The validation panel contains 6,000 images. Every ten updates, the training loop could score the entire panel, or score a prefix and return to training if very few predictions are correct. A third option becomes available after a prefix. If another partial check looks unpromising, the device can finish the panel in one batch. Which of these decisions can justify paying for an extra read?

Two comparisons give different answers. On a residual network, a screen reduced time per verified hit by 15.1% and 21.8% relative to full validation, yet the differences fell to 1.6% and 2.4% against a simpler two-look screen. On a plain network, changing the implementation of full validation produced a larger measured benefit than adding the screen to that implementation. The same count of omitted images can have different value on the two networks.

We separate three questions. First, at what price does any screen become worthwhile? Second, below that price, how much work can a sequence save? Third, does a price measured in isolation predict a complete run? The first question leads to a sharp distinction between committing to a list and allowing an early return to full evaluation. The second depends on the distribution of failing counts. The third requires measurements and can fail even when the first two answers are exact.

### Related work and scope

[Arviv and colleagues](https://arxiv.org/pdf/2607.08522#page=8) study how much data model evaluation requires. [STAVAT](https://proceedings.mlr.press/v335/vossler26a.html) addresses sequential tier placement. [Asyncval](https://arxiv.org/abs/2202.12510) changes the schedule by separating validation from training. Our setting fixes a synchronous checkpoint grid. The test may reject a candidate early. A positive decision still requires the full count.

[Novikov](https://arxiv.org/abs/2210.07203) optimizes group sizes with group-dependent costs for sequential hypothesis tests. [Kalman and Moscovich](https://arxiv.org/abs/2606.15237) optimize stopping for binary ensemble votes under disagreement constraints. Both are close precedents for the policy calculations. Our question is the largest price a constrained screen can afford compared with a single observation.

[Multistage testing](https://arxiv.org/abs/0712.0721) already charges for stages and observations. [Alpha spending](https://doi.org/10.1111/rssb.12379), [finite-population audit sampling](https://arxiv.org/pdf/2604.06116#page=19) and [power comparisons under stopping](https://arxiv.org/pdf/2101.11595#page=15) offer ways to allocate risk. We use an error constraint on the whole decision at each possible passing count. Appendix C presents the free-observation comparison that motivates the paid problem.

[Hill and Kertz](https://digitalcommons.calpoly.edu/rgp_rsr/57/) give the bounded-process envelope that appears in our numerator. [Jones](https://www.sciencedirect.com/science/article/pii/0047259X9090038J) studies prophet inequalities with observation costs. [Batched Pandora's Box](https://arxiv.org/abs/2609.04059) also asks how the choice of inspections changes value. Here the comparator is the best admissible one-look test on the same nested information. We optimize the ratio of expected correct-stop reward to expected charged reads and construct experiments that attain the two bounds simultaneously. We make no priority claim for observation costs, the free envelope or the underlying concentration inequality.

## 2. The price of an observation

Each candidate has a hidden state. A full evaluation gives the right decision. A **look** reveals one of $d$ nested observations. From any later observation a policy can reconstruct all earlier ones. Looking does not alter subsequent evidence. A correct early decision at index $i$ earns $g_i\ge0$. A wrong one earns zero. The allowed vector of error probabilities across states remains allowed when any coordinate decreases.

A **committed list** visits prespecified indices in order until a decision or exhaustion. A wrong decision still incurs charges for the rest of the list, so mistakes cannot save future charges. An **adaptive screen** can also jump ahead or abandon screening and complete in full. We charge every visited look, allowing the adaptive upper bound to count just those visits. Risk must hold conditional on the entire chosen list for committed designs, or on the chosen first index for adaptive designs. A mixture that allocates extra risk to a rare first index is outside the comparison.

Write $s_i$ for the best probability of a correct early decision at look $i$ alone, $a$ for the analogous blind probability and $b$ for an upper bound on $s_d$. With expected gross reward $B$ and charged look count $L$, define
$$
G=\max_i g_i s_i,\qquad r_*=\sup_{\text{admissible screens}}\frac{B}{\mathbb E L}.
$$
At common price $r$, a positive net saving is possible exactly when $r<r_*$. The option of direct completion always has zero net value.

### Why a committed list breaks even at one look

Let $S_i$ be the probability of a correct stop by index $i$. A one-look rule can simulate the entire history up to $i$, returning a decision only if one was reached. This cannot increase any error probability, so $S_i\le s_i$. If the preceding scheduled probability is $S_j$, the new correct-stop mass is at most $S_i(1-S_j)$. The charge is due with probability $1-S_j$. Thus each position earns at most its charge probability times $g_i s_i$. Summing gives $B\le G\mathbb E L$. A single look attains the same supremum. This is Theorem 1 in [Appendix A](PRICE.md). It also handles different nonnegative prices attached to indices.

The result concerns the sign of the best net saving. At half the one-look threshold, for example, the sharp committed envelope with $a=0.01$ and $b=1$ rises from $0.50G$ at one look to $0.995G$ at two. Theorem 3 gives the full value curve. More cheap checks can be valuable even when they leave the break-even price unchanged.

### What abandonment buys

With $0<a\le b$ and $d\ge2$, Theorem 2 gives the sharp worst-case adaptive factor over nested experiments,
$$
\frac{r_*}{G}\le U_d(a,b)=
\max_{a\le S\le b}
\frac{1+(d-1)(1-(a/S)^{1/(d-1)})}{1+S-a}.
$$
The proof controls gross reward by the successive ratios of cumulative correct-stop probabilities. Their product is fixed once the endpoints are fixed. Equal ratios maximize the sum of the gains. Every path pays for the first observation, and each correct stop beyond it requires another charge. Optimizing these two bounds together gives the denominator. A label revealed at the first look can route each surviving candidate directly to its one useful later observation. The sharp construction uses freely chosen rewards and a passing state that has zero population mass but remains protected by the risk cap.

For $a=0.01$ and $b=1$, eleven possible looks give $U_{11}=3.026$ and arbitrarily many give $3.412$ to three decimals. Ignoring additional charges would instead give a gross-reward envelope of $1+\ln(100)=5.605$. These are worst cases over information structures. The uniform panel below imposes much more structure.

![Figure 1. Two different benchmarks. A shows the largest adaptive price factor over nested experiments at failure share one. Dotted lines give the limits as the grid grows. B shows the best single-look gross saving on a large uniform panel with one failing count, as a percentage of full work conditional on failure.](figures/bounds.png)

## 3. From nested information to a finite panel

The panel has $N$ items, $K$ correct predictions and a passing threshold $T$. A prefix of length $n$ in a fresh uniform permutation has a hypergeometric count. Impose probability at most $\alpha$ of ever rejecting, separately at each $K\ge T$. If a fraction $\varphi$ of candidates fail, $a=\varphi\alpha$ and $b=\varphi$. A randomized lower-tail test sized at $K=T$ maximizes rejection power simultaneously for all failing counts. Let $\pi(n)$ denote that power averaged over failures. With linear savings $g(n)=1-n/N$, the optimal single price is
$$
G=\varphi\max_n (1-n/N)\pi(n).
$$

### When failure is difficult to detect

For a single failing count $k$, let $T/N$ tend to $p$ and the standardized shortfall $(T-k)/\sqrt{Np(1-p)}$ tend to $D>0$. In the dense limit, an unseen fraction $x$ leaves a standardized separation of $D\sqrt{(1-x)/x}$. Proposition 5 in [Appendix B](PANELS.md) yields
$$
G/\varphi\ \longrightarrow\ \max_{0<x<1} x\,\Phi\left(D\sqrt{(1-x)/x}-z_\alpha\right),
$$
where $z_\alpha$ is the upper $\alpha$ quantile of the standard normal distribution. Close failures require long prefixes, which leave little work to save. For a mixture one must average powers before maximizing. Substituting a mean count can change the estimated threshold.

### A nine-item counterexample

Take $N=9$, $T=2$, and let every observed candidate have one correct prediction. Retain the 1% constraint at every passing count. The best single look over all lengths earns $4/225$. Inspect seven items. If any is correct, finish in full. Otherwise reject with probability $9/25$ and, on the remaining paths, inspect the eighth item. Reject there only if all eight are wrong. On a passing panel the second rejection is impossible. The first has probability at most $(9/25)/36=0.01$.

The extra reward is $16/2025$ at a mean cost of $32/225$ extra reads. This policy raises the break-even price by a factor of $325/257$, about 1.26. The improvement depends on skipping the eighth read for most candidates. Following the same list whenever the first decision is inconclusive would forfeit the advantage.

This example has two distinct extensions. With one failing count, fixed $T\ge4$ and $\alpha=T/N^2$, Proposition 7 approaches a factor of at least $2-1/T$. With mixtures, Theorem 8 bounds the factor by $1+\ln(N-1)$ and constructs a lower bound of $(1/2-o(1))\ln N$ at very small risk. Conversely, on a fixed grid of fractions with fixed risk, Proposition 9 gives convergence to one if negligible failure mass lies at shortfalls comparable to $\sqrt N$. The intermediate regime matters for practical panels.

### A certificate for the empirical distributions

We treated each of the 12 archived full-check count distributions as a separate population. The distributions cross two tasks with six study and network combinations. They reuse the same benchmark panels. Each checkpoint has equal weight within its distribution. We retained passing checks when charging the first and subsequent reads. On $N=6000$ items we allowed all eleven multiples of 512 through 5,632 as possible prefixes, including adaptive jumps. At 1% risk, the adaptive critical price is between $G$ and $1.011G$ in every distribution under linear savings.

The upper bound uses a multiplier for risk at the boundary count. Relaxing the other passing constraints can only increase the optimum. For each fixed first length, a backward recursion compares rejection, completion and every later observation. An [integer verifier](price/certify.py) checks the stored multipliers with outward rounding and compares the upper bounds with attainable single-look values. It avoids resolving a small gap by subtracting two floating-point estimates. These are conditional certificates for the recorded mixtures. They give neither population coverage nor a bound on the percentage change in elapsed time.

## 4. Which prices can a device supply?

Suppose an uninterrupted chunk of $h$ items costs $t(h)$, including the read. Inserting a split at $n$ after $m$ items have been processed costs
$$
r(m,n)=t(n-m)+t(N-n)-t(N-m).
$$
For a single look, crediting only correct rejections gives expected net saving $\varphi\pi(n)t(N-n)-r(0,n)$. A predicted saving requires the cost of splitting a batch to fall below the expected cost of the suffix avoided.

The connection extends to any realized sequence $0=n_0<n_1<\cdots<n_j<N$. Write $I=1$ if the screen rejects at the last index and zero if it completes. Summing the split costs cancels all intermediate suffixes, leaving the path cost
$$
C=t(N)+\sum_{i=1}^j r(n_{i-1},n_i)-I\,t(N-n_j).
$$
This identity is exact for additive chunk prices. For the conservative score one credits only correct rejections, and a committed list pays its remaining split charges on errors. If $t(h)=c h+r$ for positive chunk sizes, every split costs $r$ and the avoided suffix is $c(N-n)+r$. Even this simple hardware model changes the reward from a linear image fraction.

**Charging for launches.** A batch that ends in rejection still costs one launch, just as direct validation does. Write $w_i=c(N-n_i)$. The one-look critical launch cost under affine prices is consequently
$$
C_1=\max_i \frac{w_i s_i}{1-s_i}.
$$
For $0<a<1$ and finite positive $C_1$, Proposition A.1 bounds the adaptive critical launch cost by $C_1[F_d(a/z)-z]/(1-a)$ where $z=\min(b,a^{1/d})$ and $F_d$ is the numerator function in Theorem 2. This result accounts for the dependence of the avoided suffix price on the launch cost. At $a=0.01$ and $b=1$, the unlimited-grid factor is $4.652$. Here the unsplit baseline also pays for a launch. Repeating the integer comparison under affine costs gives a factor at most $1.030$ on all twelve empirical distributions. These bounds hold within their respective cost models.

A lower bound on every split price permits a common-price upper bound for adaptive rules. Measurements of $r(0,n)$ alone do not give that lower bound. A device can be faster on two smaller chunks, and contention or memory layout can change their costs. An observed clock also credits time avoided on erroneous rejections. The cost-aware theorem therefore supplies a diagnostic, with assumptions to test before using it to select a policy.

### Estimating the price threshold from prior counts

For known prices, consider committed lower-tail rules with nonincreasing rewards. As the full count rises, coupled prefix counts rise and the first rejection moves later or disappears. The expected net score is nonincreasing in the full count. Proposition 4 uses this ordering to bound expected regret of empirical maximization over any such fixed family by $R\sqrt{\pi/(8m)}$, for $m$ independent identically distributed full counts and score range at most $R$ per rule. A two-action construction gives a lower bound of $R/(16\sqrt m)$. The rate does not require counting schedules. Checkpoints within one start are correlated, so inserting the number of archived checkpoints for $m$ would be unjustified.

Proposition A.2 allows arbitrary dependence within each start and unequal numbers of observed checkpoints. Suppose $m$ independent starts from one law each contribute at most $H$ checks. Let $p$ be the expected fraction of those slots that are occupied. The selector uses all counts. If every score lies in $[-R,R]$ and has range at most $R$, its expected regret per check under the length-weighted count law is at most
$$
R\frac{\sqrt{\pi/8}+\sqrt{1-p}}{\sqrt{mp}}+2\epsilon,
$$
where $\epsilon$ bounds any approximation error in the per-count scores uniformly. The proof draws one random slot per start only for analysis. Repeating one informative observation throughout a start gives a matching worst-case rate. This is a learning guarantee for a stable workload. A change of device or count law requires additional evidence.

## 5. Training experiments

The five [paired comparisons](EVIDENCE.md) used small convolutional networks on noisy CIFAR-100 and resized Tiny ImageNet. The targets were 486 and 117 correct predictions out of 6,000. A full pass was required at the first successful check on a late grid. A rejected checkpoint left training unchanged. All results are conditional on one Apple M1, the chosen panels and early targets. There were 165 failed attempts among 1,680. Different arms on a given start shared initialization and minibatch order, then trained independently.

Let $W_{ia}$ denote time on start $i$ under arm $a$ and $H_{ia}$ indicate a verified hit. We report $C_a=\sum_i W_{ia}/\sum_i H_{ia}$, with failures paying through update 240. Relative savings against $b$ are $100(1-C_a/C_b)$. The clock included initialization, preparation, training, scoring, synchronization and decisions. Development, tuning, shared loading, warm-up, writing and final audits were outside it. Intervals are pointwise 97.5% paired bootstrap ranges from 20,000 resamples of starts. They do not adjust for selecting contrasts after inspection.

### Controls and error protection

The two earliest studies used the within-start average of two full controls for the primary comparison. Later comparisons used a single full control and changed the implementation across studies. A [joint screen](../readcost/CAP.md) chooses rejection regions and future prefix lengths using a development model with a charge for extra reads. A simpler control first reads 2,560 images, then reads to 4,096 only for an intermediate range of counts. The [history rule](../plaincheck/THEORY.md) deliberately revisits examples that the previous checkpoint got right, pads to a fixed size and samples additional images uniformly. Its conditional test accounts for that selection. This policy lies outside the uniform-prefix certificate.

On a passive path the first passing checkpoint is determined independently of screening randomness. A valid marginal test there suffices for that first hit if sampling is independent of the path and predictions are invariant to batching and order. History-dependent tests require the corresponding conditional protection. The 1% cap is per protected decision. It does not control the chance of any error across all starts or guarantee recovery after a miss.

![Figure 2. Validation images and elapsed time per verified hit in two studies with 36 starts per task. Bars are paired intervals for time. A negative reduction means the screen cost more. The two-look comparator already removes most of the work saved by the joint policy.](figures/training.png)

### What the clocks showed

On the residual network, the joint screen saved 15.13% and 21.78% against full checking. Against the two-look control the differences were 1.62% with interval [−0.15, 3.47] and 2.41% with interval [0.23, 5.01]. Only 17 of 36 Tiny ImageNet starts succeeded, one below the required minimum. The [replication](../replicate/results/REPORT.md) therefore failed its primary two-task criterion. The separate added-value criterion also failed. Against a control that could stop early along a fixed order, the intervals for the joint advantage included zero on both tasks. The joint policy increased reads from 267 to 430 and from 486 to 783.

On the [plain network](../plaincheck/results/REPORT.md), the full implementation combining a packed optimizer and full-panel batches saved 4.48% and 6.03% relative to the previous full control. The history screen increased reads from 97 to 161 and from 212 to 328. It reduced scored images by 13.70% and 18.23%. Time savings were 0.11% with interval [−2.71, 2.76] and −0.22% with interval [−3.92, 2.50]. Both intervals allow modest gains or harms. Neither a proof of equivalence nor a demonstrated speed advantage follows.

### Why a later start remains a serious alternative

A delayed full schedule can omit entire checkpoints. It can also pass over the first hit. Once a recorded run stopped, subsequent outcomes were unavailable. A delayed start chosen using an earlier residual session skipped 7 of 32 recorded hits on CIFAR and 3 of 17 on Tiny. Depending on unobserved continuations, the modeled savings span the measured gain of the joint screen on CIFAR. A hindsight schedule assuming persistent passes can outperform the screen on either task. Appendix D gives the bounds and the evidence against assuming persistence. A fair contest requires continuing training beyond the first hit or assigning schedules prospectively.

## 6. Forecasting wall time

An [earlier synthetic pilot](overlap/README.md) missed its two-percentage-point tolerance on ten of twelve comparisons. An [archived forecast](predict/README.md) using the later workload's image and read counts called all ten residual directions correctly. An always-positive guess matched that performance. Substituting earlier counts missed all three available Tiny ImageNet intervals. This motivates a separate [timing protocol](dial/PROTOCOL.md) which freezes prices, decisions and predictions before measuring the evaluation paths.

### What was fixed before evaluation

The calibration timed 23 chunk sizes in 12 interleaved repetitions for each combination of seven execution settings and two output widths. The settings comprised three plain CNN widths, two residual widths, a small vision transformer and a CPU implementation of the smallest CNN. Each met four streams of counts, one per task and source architecture. The forecasting algorithm used counts from the earlier study to choose single and adaptive screens. An integer check verified all 84 policies, including the image-only controls. The largest rejection probability over passing counts was below 0.01.

The [frozen forecasts](dial/FREEZE.md) precede the evaluation clocks. The count archives were public, and the later schedules entered the whole-loop predictions. For each of 28 cells, 160 sampled checks shared their prefix counts across four policies timed in random order. These counts determined when to stop. Random inputs and random weights determined how long scoring took. The 4,480 sampled checks are repeated draws from four streams. They do not represent 4,480 independent training runs.

![Figure 3. Frozen forecasts and subsequent measurements relative to a single full batch. The dashed line denotes perfect prediction. Vertical bars show 95% bootstrap intervals over sampled checks. Each panel contains 28 cells, all on one computer.](figures/forecast.png)

### Which forecasts survived?

Of the 56 comparisons of single and adaptive screens against full evaluation, 49 forecast intervals excluded zero. All 49 predicted savings and all 49 showed savings. The declared direction test, P1, required at least four predictions on each side. It was therefore inconclusive before any timing took place. The regression of measured on predicted savings had slope 1.003, within the declared range [0.8, 1.2]. The median absolute error was 3.69 percentage points, above the tolerance of 3.00. The magnitude test, P2, failed.

A rule choosing the single screen whenever its predicted saving was positive used 79.96% of full time on the arithmetic mean of cell ratios. Always using a single look took 80.36%, the image-only choice 80.88% and direct evaluation 100%. The rule met P3. Its entire advantage over always taking one look came from the only cell in which it chose direct evaluation. Always using the adaptive policy, outside the declared P3 alternatives, took 74.76% in a descriptive comparison.

A second measurement found changes greater than 10% in 43 of 322 mean chunk prices. Retaining the original prices but substituting the actual paths changed predicted savings by a median absolute 2.36 points. Comparing these repriced paths to the observed clocks gave a median absolute difference of 1.45 points. Path differences include resampling noise. Price differences include errors of additivity. The two medians need not sum to the median absolute error.

Across 822 passing draws, two distinct checks were wrongly rejected by at least one policy. There were four missed decisions in total, one each for the single and image-only screens and two for the adaptive screen. These arms shared sampled counts. The exact risk checks concern the underlying randomized experiment, independent of realized miss frequencies.

### Comparing entire loops

We replayed 36 archived starts per stream with six policies each. The clock covered initialization, optimization steps on random inputs and the checks. All 864 executions finished with no recorded screening miss. The delayed baseline omitted all checks before the earliest recorded hit in its evaluation stream. This uses hindsight and cannot skip a recorded first hit. On both plain streams it skipped no checks, so differences between full and delayed full reflect repeated timing of the same schedule.

**Table 1.** Total seconds across 36 replayed starts. Delay uses full validation at the hindsight start. Combined applies the adaptive screen at that same start. The single and adaptive columns retain the original grid.

| Stream | Full | Single | Adaptive | Delay | Combined |
|---|---:|---:|---:|---:|---:|
| Plain, CIFAR | 13.51 | 13.20 | 13.11 | 13.35 | 13.07 |
| Plain, Tiny | 16.85 | 15.98 | 15.71 | 16.99 | 15.78 |
| Residual, CIFAR | 38.81 | 33.51 | 32.66 | 34.81 | 31.21 |
| Residual, Tiny | 53.46 | 44.39 | 42.05 | 45.84 | 38.45 |

Both declared residual comparisons passed. Relative to delay, the adaptive policy on the original grid saved 2.15 s [0.90, 3.45] on CIFAR and 3.79 s [2.32, 5.25] on Tiny. Combining delay with screening saved 3.59 s [2.50, 4.80] and 7.39 s [6.01, 8.84] relative to delay alone. Brackets give 95% paired bootstrap intervals over starts.

In an [exploratory comparison](dial/contrasts.py) against the single look, the adaptive policy reduced elapsed time by 0.66% [−0.82, 2.32] and 1.69% [0.46, 2.89] on plain streams and by 2.55% [1.29, 3.75] and 5.28% [2.91, 7.05] on residual streams. These differences concern savings at measured prices, so they can exceed a bound on relative break-even prices.

The [sixth arm](dial/README.md) delayed the start using an earlier session. Granting it an immediate pass whenever it skipped a hit reduced residual totals to 29.82 and 41.72 seconds. Those hypothetical continuations put it ahead of the adaptive arm on the original grid. Whether this competing schedule would retain its hits in actual training remains unresolved.

## 7. Interpretation

For a fixed validation grid, start by measuring full validation and the cost of splitting it. Estimate a power curve from earlier complete counts. If a single split is already profitable, several cheap looks may increase net savings. If the charge depends only on the destination index and every single look loses, Theorem 1 rules out a profitable committed list. For path-dependent prices one must first bound the incremental charges. Before ruling out adaptive screens, check whether prices are common, rewards match the model and the empirical distribution resembles the intended workload.

The distinction matters most when a first hit is essential. If the endpoint permits any later checkpoint, tune a delayed full schedule on separate starts as well. A [wider network](../transferlab/results/REPORT.md) reached 55% on all three starts at its first scheduled check. There were no failed checkpoints to shorten. None of the five training studies passed its primary test on both tasks. A second machine, realistic later targets with both passing and failing checkpoints, and independently selected schedules remain important tests of external validity.

## Reproducibility

The [reproduction guide](README.md) separates evidence replay, numerical exploration and exact certificate checks. The [training records](EVIDENCE.md) retain all failed attempts and missed criteria. Appendix A gives the general paid bounds, Appendix B treats uniform panels, Appendix C proves the free-observation reduction and Appendix D documents the training comparisons. Computational checks and internal AI reviews provide reproducibility evidence. The manuscript has not undergone external peer review.
