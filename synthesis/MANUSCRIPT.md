# Statistical Limits and Computational Costs of Sequential Validation in Neural Network Training

*Statistical limits and paired timing experiments on one Apple M1*

## Abstract

**Purpose.** A partial validation check can rule out a training checkpoint early, but each intermediate decision can force the host to wait for an accelerator. How much can more decisions save?

**Methods.** We bound the savings on failing checks for a uniformly sampled validation panel when intermediate decisions are free. We then measure the costs that this idealization removes. Five paired experiments on one Apple M1 cover 1,680 attempts, including 165 failures.

**Results.** A single sequential rule can approach a classical bound on the value of extra observations when the benefits of early exits are flexible. With cost proportional to images processed, the two-look bound remains sharp. With three or more looks, every fixed grid size and risk level has a strictly smaller supremum. As the risk limit tends to zero, that distinction vanishes in relative terms when the panel can grow with the grid and risk level. On a plain CNN, history-based screening cut images scored by 13.70% and 18.23% while time per verified hit changed by less than 0.23% on either task. A simple two-look rule captured most of the larger residual network gains. In a separate 55% CIFAR-10 development study, every start passed on the first scheduled check, leaving no failed check to shorten.

**Conclusion.** Scoring fewer images did not reliably shorten the time to a verified hit. No experiment passed its primary test on both tasks.

**Keywords:** Sequential validation, Neural network training, Early rejection, Computational cost, Risk control

## 1. The cost of finding the first hit

Consider a checkpoint where the model gets 485 of 6,000 predictions right and needs 486 to pass. A full check tells us to continue training. A partial check might give us the same answer sooner. But on a checkpoint with 486 correct, the same shortcut risks skipping the first success. Waiting for a later success can cost additional training, and a later success may never occur.

We ask how much time screening saves **at a fixed monitoring frequency and with full verification of every hit**. Two comparisons matter. First, how much does a screen save once the full check receives the same implementation improvements? Second, does choosing each new sample size from the predictions so far improve on a simple prespecified sequence of checks?

### Related work

Sequential evaluation can filter weak models or certify a benchmark score against a threshold. [Arviv et al.](https://arxiv.org/pdf/2607.08522#page=8) study early termination in model evaluation. [Vossler, Xia and Feng](https://proceedings.mlr.press/v335/vossler26a.html) use stratified sampling for benchmark tier assignment. [Zhuang and Zuccon](https://arxiv.org/abs/2202.12510) address checkpoint costs by overlapping validation with training. Here one device executes both workloads, and each decision to continue training must wait for its validation result.

[Bartroff](https://arxiv.org/abs/0712.0721) studies variable stage sizes with separate observation and stage costs. [Silva, Kulldorff and Yih](https://doi.org/10.1111/rssb.12379) optimize sequential binomial tests by linear programming. In [Appendix B.4 of their audit study](https://arxiv.org/pdf/2604.06116#page=19), Kato and Nakagawa inspect selected items completely and sample the remaining population. These precedents motivate our controls and conditional test. The error-spending comparison also draws on [Tarima and Flournoy](https://arxiv.org/pdf/2101.11595#page=15), who study fixed interim levels for independent exponential-family observations. Here one latent order samples a finite panel without replacement. As the panel total changes, the possible observations change too.

A [bounded prophet inequality](https://digitalcommons.calpoly.edu/rgp_rsr/57/) due to Hill and Kertz compares the expected maximum of bounded observations with the best expected return from stopping online. The same numerical factor occurs in our analysis. Our question concerns its attainability when the powers of every test must come from a common population, and when earlier exits must save exactly the fraction of images left. We give the [reduction and related pricing results](FACTOR.md) to make the distinction precise.

## 2. Experimental design

### Workloads and targets

For each task we took three disjoint, class-balanced subsets of the training archive. We trained on 12,000 images, monitored a fixed panel of 6,000 and audited terminal accuracy on a separate 2,000. We kept the official evaluation sets closed. CIFAR-100 received fixed Gaussian pixel noise with standard deviation 32, clipped to the range 0–255. This is a custom corruption. We resized Tiny ImageNet training images from 64 × 64 to 32 × 32 by bilinear interpolation. The [data record](../late/DATA.md) and [split specification](../late/PROTOCOL.md) document the source archives and sampling.

Six development trajectories per task determined the [targets and first checks](../late/calibration/policy.json). We took each trajectory’s highest count through update 160, then the lower median of the six maxima, subject to a floor of twice chance performance. Monitoring began at the earliest development hit. The same settings applied to both networks.

**Table 1.** Validation thresholds and monitoring windows for the paired experiments

| Task | Required correct | Accuracy | First update | Last update |
|---|---:|---:|---:|---:|
| Noisy CIFAR-100 | 486 of 6,000 | 8.10% | 140 | 240 |
| Tiny ImageNet | 117 of 6,000 | 1.95% | 100 | 240 |

We checked every ten updates. A **hit** was the first fully verified count at or above target on this late grid. An early rejection ended only the current check. Training continued unchanged until a hit or the update limit. A hit before the grid began was outside the endpoint.

The [plain network](../crossings/training.py) used three stride-two convolutions with 24, 32 and 64 channels. The residual variant added a two-convolution residual block at each of the last two widths. Both used FP32 AdamW with learning rate 0.003, weight decay 0.01 and minibatches of 64. After monitoring began, each unscreened check scored 6,000 images for every 640 training examples. This workload gave monitoring an unusually large share of the computation.

### Timing and inference

A start fixed the task, architecture, initialization and minibatch stream. Each policy trained independently from scratch on Apple MPS. We alternated task order and balanced policy position within blocks of four or six starts. We charged initialization, batch preparation, reordering, training, inference, decisions and waits. Shared data loading, synthetic warm-up, development, result writing and terminal audits were outside the clock.

For policy $a$, let $W_{ia}$ be elapsed time on start $i$ and $H_{ia}$ indicate a hit. A failed attempt pays through update 240. Cost per hit and percentage savings against reference $b$ are

$$
C_a=\frac{\sum_i W_{ia}}{\sum_i H_{ia}},
\qquad S_{a,b}=100\left(1-\frac{C_a}{C_b}\right).
$$

Positive savings favor the candidate. We drew 20,000 bootstrap samples of starts with replacement per task and architecture, using the same indices for all policies. Brackets give nominal 97.5% bootstrap intervals using ordered values 250 and 19,750. Undefined draws counted as negative infinity. The intervals describe variation across starts conditional on the panels, policies and device. They give no simultaneous coverage across all reported contrasts.

Each primary comparison required both tasks to show at least 5% observed savings, a lower endpoint above zero, at least half the reference starts successful, matching success flags, stopping updates and secondary counts, and a clean integrity audit. The first two experiments averaged duplicate full controls within each start and required the ratio of their total times to lie between 0.9 and 1.1. We retain the separate decisions and all attempts.

### What the screens observe

A **read** transfers the scoring result to the host. The optimized full check uses one read, even when inference takes several batches. A **prefix** is the first part of a randomly ordered panel. The one-look rule rejects after 3,584 images at counts of at most 265 on CIFAR or 57 on Tiny. The two-look rule first scores 2,560. It rejects at or below 181 or 37, respectively. Only counts of 182–201 or 38–44 trigger another read at 4,096, where the cutoffs are 305 or 64. All remaining paths complete the panel.

The [joint policy](../readcost/CAP.md) optimizes rejection regions together with the choice of the next prefix length. Eleven lengths are available, from 512 to 5,632 in increments of 512. A dynamic program fitted to the development counts rewards omitted images on failures, charges 250 image equivalents per additional read and penalizes each missed pass by 6,000. These are modeling assumptions. The [comparison of 2,048 labeled subsets](../readcost/COMPARISON.md) uses modeled costs on reused paths. Only selected policies entered live timing.

The **fixed** control follows a development-selected sequence from an earlier family of cutoffs. **Flexible** can decline an eligible rejection or complete early while retaining a fixed order of intermediate reads. **Adaptive** can also choose the next length within the same cutoff family. Comparing adaptive with flexible tests the choice of length more directly than comparing joint with full.

## 3. What can previous predictions guarantee?

The [history screen](../plaincheck/THEORY.md) revisits images classified correctly at the previous check. The previous check may itself have ended early. We derive a condition that distinguishes histories strong enough to force a rejection from those that merely change its probability.

Let $N$ be the panel size, $T$ the target and $L$ the prefix length, with $0<2T\le L<N$. Let $F_{M,d,\ell}(x)$ denote the probability of at most $x$ correct in $\ell$ uniform draws without replacement from $M$ items with $d$ correct. The first check uses the ordinary uniform one-look rule. Thereafter, take the set $A$ of previously observed correct image IDs, with $|A|<T$. Pad it uniformly to $T$ items, then sample $\ell=L-T$ uniformly from the remaining $M=N-T$. Reevaluate every sampled item. If the padded group and the additional sample have $c$ and $x$ correct respectively, reject when

$$
F_{M,T-c,\ell}(x)\le\alpha,\qquad \alpha=0.01.
$$

**Validity.** Fix the potential predictions before sampling. Conditional on the padded group, a passing panel has at least $T-c$ correct outside it. Adding correct items can only increase the count on the same sample indices. Thus rejection is most likely at $T-c$, where the discrete lower-tail test has probability at most $\alpha$. Averaging over the padded group preserves the bound.

**Lemma.** Suppose the current panel falls short by $g\ge1$ correct predictions, and $j$ of its $T-g$ correct IDs lie outside $A$. Rejection occurs for every possible padding and sample if and only if

$$
F_{N-T,g+j,L-T}(j)\le\alpha.
$$

**Proof.** Suppose $r\le j$ correct items remain after padding. Then $c=T-g-r$ and $x\le r$. The lower-tail probability is bounded above by $F_{M,g+r,\ell}(r)$. This expression is nondecreasing in $r$. Turn one wrong item into a correct one while keeping the sample indices fixed. Every count at most $r$ becomes at most $r+1$. The upper bound at $j$ is attainable. Since $N\ge2T$, there are enough wrong IDs outside $A$ to pad without using any of the $j$ correct ones. Since $\ell\ge T$, the sample can then contain all $j$. This realizes the stated maximum and proves both directions.

For example, if all currently correct IDs were in $A$ and the checkpoint was six correct answers short of passing, the largest possible tail probability is at most $(2416/5514)^6<0.01$ on either task. Even the most favorable sample for the model would lead to rejection.

**Scope.** Only a full count can stop the run. Every earlier failed check advances to the first passing checkpoint on a passive training path. The conditional bound therefore protects that one hit per policy and start under fresh uniform sampling and order-invariant predictions. For rules that reuse one order and ignore prior outcomes, the first passing checkpoint is fixed independently of the order, so its marginal bound suffices. This reasoning is related to [fixed-sequence testing](https://arxiv.org/pdf/2110.01052#page=5). The [adaptive policy requires its own risk check](../readcost/CAP.md). The 1% limit does not cover all starts jointly, recovery after a miss, or training that changes in response to partial scores.

## 4. Measured results

### How the reference changed the result

The first three experiments tested screens against original and then optimized full validation. Entries below are percentage savings per hit with paired intervals. The residual transfer row was exploratory. Start counts are per task. The first two experiments used the plain network.

**Table 2.** Percentage savings in time per hit in the first three experiments

| Comparison | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|
| [One look vs original full](../late/results/REPORT.md), 16 starts | 4.86 [−8.28, 16.60] | 6.50 [0.48, 12.07] |
| [Two looks vs optimized full](../syncstudy/results/REPORT.md), 36 starts | −1.65 [−11.18, 6.73] | 8.59 [−2.04, 17.49] |
| [Joint vs optimized full](../readcost/results/REPORT.md), 24 plain starts | −14.52 [−42.00, 2.01] | 7.47 [1.45, 12.57] |
| Joint vs optimized full, 8 residual starts | 16.81 [10.12, 23.00] | 13.13 [9.80, 15.91] |

In the [first experiment](../late/FINDINGS.md), each primary arm achieved 16 CIFAR and 15 Tiny hits. Charging the six calibration paths once to each arm reduced the savings to 2.30% and 3.31%. Full validation every 20 updates cost less on both tasks but delayed 16 of 31 hits. In the [second experiment](../syncstudy/FINDINGS.md), full validation detected 36 CIFAR and 35 Tiny hits. Halving the frequency delayed 31 shared hits and lost one additional Tiny hit.

Fusing classification with invalid-value detection and removing intermediate training waits changed the comparison. Against the original implementation in the second experiment, the two-look screen saved 7.68% and 16.14%. Against the optimized control, both intervals included zero despite 14.86% and 21.73% fewer validation images. The screen required 116 and 180 additional scoring reads. In the [third experiment](../readcost/FINDINGS.md), all 24 plain starts per task succeeded. The development-selected fixed rule had the lowest observed mean time per hit on both plain tasks. The residual results rested on only six hits per task and motivated a separate replication.

### Residual network on fresh starts

The [residual replication](../replicate/PROTOCOL.md) compared six policies on 36 new starts per task. It retained stock AdamW and the optimized full control with inference batches of at most 512. Each arm achieved 32 hits on CIFAR and 17 on Tiny. Joint reduced milliseconds per hit from 1,277.50 to 1,084.27 and from 3,381.88 to 2,645.15. Tiny fell one hit short of the minimum. The [primary criterion failed](../replicate/results/REPORT.md) despite positive intervals on both tasks.

**Table 3.** Percentage savings in time per hit on the residual network

| Percentage saved | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|
| Joint vs full | 15.125 [12.611, 17.676] | 21.785 [19.577, 23.870] |
| Two looks vs full | 13.728 [10.733, 16.667] | 19.850 [17.052, 22.279] |
| Joint vs fixed | 4.040 [2.186, 6.253] | 4.093 [1.199, 7.474] |
| Joint vs two looks | 1.620 [−0.153, 3.468] | 2.414 [0.227, 5.014] |
| Joint vs flexible | 3.135 [−0.088, 8.487] | 2.044 [−0.830, 4.808] |
| Adaptive vs flexible | 3.006 [−0.032, 8.110] | 2.012 [−0.708, 4.479] |

The additional claim required positive lower endpoints for joint against fixed, two looks and flexible on both tasks. It would have failed even with enough hits. The matched-cutoff comparison in the last row also leaves the specific benefit of choosing the next length unresolved.

**The first check may have come too early.** The residual network used first-check times calibrated on the plain network. In this replication, 72 of 235 failed checks on CIFAR and 144 of 469 on Tiny came before any start had a hit. They supplied about 37% of the images the two-look rule avoided on each task. A later start might remove those checks without a screen. This count uses hindsight. A start taken from the earliest hit in the previous residual session would have missed 7 of 32 and 3 of 17 first hits. The [archive cannot decide](recovery/README.md) whether a still later full schedule matches the two-look rule, because neither the fixed cost of a removed check nor the path after a missed hit was recorded.

### Plain network with faster full validation

The [plain experiment](../plaincheck/PROTOCOL.md) compared two implementation changes with the same stock AdamW and optimized full check. **Flat** used one parameter vector and a matching gradient vector for AdamW, retaining the prior full check in batches of at most 512. **Packed full** also scored the entire panel in one forward pass. Each screen shared the packed optimizer and used one forward pass per requested chunk. **Fresh** repeated the uniform one-look rule with a new permutation at every check. History changed both the ordering and the conditional cutoff.

All six policies achieved 36 of 36 hits on both tasks. Packed full reduced milliseconds per hit from 387.66 to 370.30 on CIFAR and from 488.66 to 459.20 on Tiny. History took 369.89 and 460.22. The [primary systems comparison](../plaincheck/results/REPORT.md) fell short of 5% on CIFAR. The additional claim required a primary pass and at least 5% savings with positive lower bounds for history against both full controls on both tasks.

**Table 4.** Percentage savings in time per hit on the plain network

| Percentage saved | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|
| Flat vs prior full | 2.944 [0.507, 5.707] | 1.180 [−0.433, 3.038] |
| Packed full vs flat | 1.581 [−0.547, 3.534] | 4.906 [3.547, 6.273] |
| Packed full vs prior full | 4.478 [2.604, 6.363] | 6.028 [4.300, 7.733] |
| History vs prior full | 4.584 [1.962, 7.429] | 5.820 [1.952, 8.873] |
| History vs packed full | 0.111 [−2.710, 2.764] | −0.222 [−3.921, 2.496] |
| History vs fresh | 0.840 [−1.222, 2.933] | −0.787 [−3.232, 1.328] |
| Fixed vs packed full | −1.329 [−6.520, 2.605] | 2.522 [−0.551, 5.511] |

Fixed had the lowest observed Tiny mean at 447.62 ms. Selecting a different winner on each task after timing would require new evaluation. The design also leaves the interaction between larger batches and stock AdamW unidentified.

### Fidelity and time variation

Across the last two experiments, all six policies agreed within each start on success, stop and secondary count. The [residual audit](../replicate/BLOCKS.md) and [plain audit](../plaincheck/BLOCKS.md) found no rejected first hits or unresolved rejections. End-of-run weight digests also agreed within starts. The reports record zero conflicts across 16,135,488 and 10,957,920 overlapping prediction positions, respectively. Repeated positions count separately. This checks observed agreement and cannot establish the 1% risk bound empirically.

Dropping each balanced six-start block in turn left residual joint savings against full at 14.00%–15.95% on CIFAR and 20.56%–22.41% on Tiny. Plain packed savings stayed below 5% on CIFAR and above 5% on Tiny. History against packed full changed sign on both. These overlapping sensitivity checks cannot remove shared clock drift.

## 5. Why better rejection can save little time

A useful diagnostic counts below-target checks per hit, including checks on runs that never succeed. Subtract hits from full checks and divide by hits. In the plain cohort this gives 61/36 on CIFAR and 176/36 on Tiny. In the residual cohort it gives 235/32 and 469/17. The last ratio represents nearly 28 opportunities to shorten a check per verified hit. Nineteen of those 36 starts ran to the limit unsuccessfully. Different sessions, policies and checkpoint distributions preclude a causal comparison of architectures.

On the plain network, [conditional calculations](../plaincheck/POWER.md) held the previous history fixed and averaged over just the next draw. After the initial check, mean rejection probability on failures rose from 43.32% to 50.87% on CIFAR and from 46.83% to 53.37% on Tiny. Only one of the 176 eligible failures across both tasks met the condition for rejection under every order. In the observed runs, history produced just three and five additional early exits over fresh. Relative to packed full, it raised scoring reads from 97 to 161 and from 212 to 328 while also reordering the panel at every check.

**A break-even calculation.** Let $F$ be the price of full validation, $R$ the price of an early exit and $D$ the cost of completing after a partial check. For a fixed path, unchanged training costs and additive prices with $D>R$, the expected cost at rejection rate $p$ is $D-p(D-R)$. With $m$ checks and reference elapsed time $W$, achieving a saving fraction $s$ requires

$$
p\ge\frac{D-F+sW/m}{D-R}.
$$

In a [separate synthetic benchmark](../plaincheck/THRESHOLD.md), even free reordering at 3,584 images required 74.6% early exits to save 5% on plain CIFAR. Preserving every hit allowed at most 61/97, or 62.9%. That estimate assumes the same prefix at every check and fixed costs.

An [exploratory calculation](../plaincheck/ENVELOPE.md) instead allowed an oracle to choose full validation or any of eleven uniform prefixes using the true count at each check. Each count test had to be valid conditional on the chosen length and history. The calculation forced completion at true hits, fixed the reference path and used [separately measured prices](../plaincheck/ORACLE.md). The resulting estimated ceilings were 2.49% and 5.92%. They do not bound time after a real missed hit, history-based sampling, multiple reads, or policies that distribute risk across lengths.

### Could the savings have been forecast?

An additive timing model had already failed once. In a [synthetic pilot](overlap/README.md) it missed a two-point tolerance in 10 of 12 comparisons and predicted the wrong direction in three. Six timing blocks were too few for that tolerance: the 95% half-width exceeded two points in every condition. Block scatter could account for seven of the ten misses. The other three remain unexplained.

We then [wrote down a rule](predict/README.md) and replayed it on the archive in time order. The outcomes were already known, so this is not a prospective test. A screen that avoids $U$ images with $R$ extra reads saves time in the linear model when $cU>rR+A$, where $c$, $r$ and $A$ price an image, a read and the setup. Prices come from one earlier session, and noise from the identical control arms of the second experiment. The rule names a sign only when a 95% range excludes zero. It abstains when the network or code has changed.

Given the check counts of the target session, the rule abstained on all six plain contrasts and called all ten residual contrasts correctly. Those ten share one session, and always predicting a saving would also have been right on them. With counts taken from the earlier eight starts, the range missed the recorded saving on Tiny in all three contrasts available. The −14.52% result on plain CIFAR lies outside the range as well. One start accounts for most of that loss. Without it the loss is 5.16%, but we have no recorded cause and no ground for removing it. Against a still later full schedule the rule abstains on both tasks.

### How much can randomized lengths buy?

Consider one fresh uniform prefix. Let the budget $\alpha$ limit the probability of rejecting a passing panel at each checkpoint, conditional on the past. There are two different safety promises. A separate budget holds at every chosen length. A shared budget holds after averaging over the choice of length. Requiring the latter allows a rare choice to have conditional risk above $\alpha$. Neither promise allows pooling risks across checkpoints.

Let $G$ be the best expected saving against full validation on a given failure under separate budgets, with direct validation always available. Let $H$ be the best saving with a shared budget and an additional risk limit $\beta$ at each selected length. If the largest excess cost of completing a staged check is $D$, then for $\alpha\le\beta\le1$,

$$
G\le H\le(2-\alpha/\beta)G+(1-\alpha/\beta)D.
$$

A higher-risk test can be made separately valid by mixing it with completion at the same length. This gives a piecewise linear bound in its risk. The chord over the allowed interval yields the display. The [full proof and sharp examples](THEORY.md) show when the constants can be approached even at ordinary target prevalence. The general argument has antecedents in [random sample sizes and concave envelopes](PRIOR.md).

In the 11-length experiment, sharing a 1% budget increased the ceiling from 2.491% to 2.515% on CIFAR and from 5.917% to 5.993% on Tiny. An [additional benchmark](BOUNDS.md) priced the permutation and moved the remaining images only when needed. On the 100-output model, rejecting at 1,536 images took 12.68 ms instead of 15.76 ms. Completing took 45.20 ms against 38.28 ms for direct validation. After charging both paths, even an oracle choosing between three lengths and direct validation could save at most 2.62% on CIFAR and 6.48% on Tiny at these prices. These are calculations on archived trajectories and synthetic inputs.

### Why a missed first hit need not invalidate the ceiling

Let $S>0$ count first hits under direct validation. Let $B$ sum training costs and lower bounds on all failed checks before first hit or horizon. Each eventual detection costs at least $c$ to confirm. For total cost $Z$ and number of verified hits $J$, we have $\mathbb E Z\ge B+c\mathbb E J$. With unchanged training through first hit and no early abandonment, $J\le S$. When $B\ge0$ and $\mathbb E J>0$,

$$
\frac{\mathbb E Z}{\mathbb E J}\ge c+\frac{B}{S}.
$$

This uses only the nonnegativity of additional costs after a miss and the price floor for confirmation. The oracle attains equality if it can minimize each failed check and buy the cheapest completion on every first hit. Raw time alone behaves differently because a run that misses a terminal hit can be cheaper. The result concerns a ratio of expectations under fixed paths and additive prices. It gives no limit on the speed of a method that changes training or skips checkpoints outside the modeled rule.

### What if every intermediate count were available?

A screen can jump to the next requested prefix using the predictions observed so far. For a fixed latent uniform order, suppose instead that we can see the count at every grid point for free. The [sequential comparison](SPENDING.md) shows how to preserve a jumping policy's cumulative rejection probabilities at the threshold. At each look, spend the next increment on the lowest counts among survivors. Randomize at a single boundary. At every deadline this weakly raises rejection probability for every failing total and weakly lowers it for every higher passing total.

The proof transports already rejected counts to the next look. Under the threshold total, adding mass first at the smallest surviving counts maximizes every lower tail of the stopped distribution. A monotone likelihood ratio transfers that ordering to other totals. Sampling without replacement changes the support, so the proof separately tracks stopped mass that later lies outside threshold support. This is related to [group sequential power and boundary crossing results](SPENDING_PRIOR.md). The comparison requires free access to intermediate counts. A replacement that inspects every prefix can be slower on a real accelerator.

The resulting [multi-look limits](MULTIPLE.md) grant favorable prices at each possible exit. On noisy CIFAR-100 the eleven-length calculation bounds savings at 4.53% even with intermediate decisions free. For the three deferred lengths it gives 4.60% on CIFAR and 10.95% on Tiny. These estimates assume that every route costs at least the prescribed price floor at its endpoint. Synthetic timings alone cannot establish those floors. Even with these prices, one cannot generally maximize rejection power at all deadlines at once. For a panel of four bits with two needed to pass and only one correct, look after one or two bits at risk $1/6$. Savings of three or two units give a bound of 1.25 if each deadline is optimized separately. The true best common rule saves exactly one unit in expectation. The [small-panel tests](test_spending.py) compare an exact recursion against an independent optimization over all binary history prefixes.

**How much can extra looks buy?** Consider a common policy for a population of failing counts. Let the benefit of an exit at each of $d\ge2$ looks be nonnegative, decreasing with delay, and independent of the count. Write $G_1$ for the best single look with its own risk budget, and $H_d$ for the best sequential saving with free observations. Then

$$
H_d\le G_1[1+(d-1)(1-\alpha^{1/(d-1)})]\le G_1[1+\log(1/\alpha)].
$$

To see why, let $\pi_i$ denote the best single-look rejection probability at look $i$, and let $g_i$ denote its reward. Any cumulative rejection event by that deadline is itself a level-limited test, so its power is at most $\pi_i$. Since $g_i\pi_i\le G_1$, summing the reward drops times these powers amounts to bounding a staircase by the curve $\min(1,G_1/g)$. Bounding the area by an integral gives the logarithm. The geometric mean inequality sharpens it for a fixed grid size.

The upper factor follows from Hill and Kertz by visiting the possible rewards in reverse order and letting them disappear at a random time determined by the single-look powers. The [matching construction](SPENDING.md) combines failure types that become distinguishable at different scales. A small early blind spend uses nearly the whole risk budget. Each later test recovers the newly distinguishable type with vanishing error. For suitable rewards the ratio approaches the first factor at any fixed limiting target prevalence strictly between zero and one. This sharpness uses flexible prices and a mixture of failing counts. The factor concerns savings on failing checks. Its limit does not multiply overall training speed.

### What changes when each image costs the same?

**Theorem.** Suppose $0<\alpha<1$ is fixed and an exit after $n_i$ of $N$ observations earns exactly $g_i=(N-n_i)/N$. For each fixed $d\ge3$ there exists a constant $\eta(\alpha,d)>0$ such that, for every population size, passing threshold, grid and mixture of failing counts,

$$
\frac{H_d}{G_1}\le 1+(d-1)(1-\alpha^{1/(d-1)})-\eta(\alpha,d).
$$

Two looks are different. With one failing count and direct image prices, free access to both looks can simulate the randomized one-look mixture by ignoring the unused prefix. The two-length example in the [one-look proof](THEORY.md) approaches $2-\alpha$, matching the upper bound.

**Proof outline for three or more looks.** Near equality requires the remaining image fractions to fall in a geometric progression after normalization. In particular the second look sees a nonvanishing fraction of the panel, and the last leaves a nonvanishing fraction of the first look's remaining images. At the same time the first decision must spend nearly all the risk, the second look must still lack power for some failures and the final decision must catch almost every failure.

Select a failure type with first-look power approaching the risk level, second-look power bounded away from one and final detection approaching one. Such a type exists because the first and last average shortfalls vanish while the middle shortfall stays positive. If the variance scale of the remaining count grows, the second-look condition limits the mean separation. On a set of typical passing observations at the last look, the failure likelihood ratio then stays bounded below. A valid rule must leave some of that mass undetected.

If the variance scale stays bounded, the near-indistinguishability of the first observation forces its sample fraction to vanish. Both populations have only a bounded number of minority bits. A prefix containing only the majority bit retains positive probability through the last look under both totals. The first decision has already spent nearly all the allowed risk on that word. Later decisions cannot catch its remaining failure mass. Both cases contradict near equality. The [full proof](LINEAR.md) gives an existence result. It does not quantify the limiting gap.

An [exact enumeration](LINEAR_CHECK.md) covered 11,502 combinations of small panels, grids, failing counts and risk levels. At 1% risk the largest ratio for three looks was 1.901, below the general bound of 2.8. These checks test the recursion. They cannot establish an asymptotic result.

**Numerical limits on the experimental grid.** At 1% risk, we also [certified bounds](GRID_BOUND.md) using the eleven lengths 512 through 5,632 on a 6,000-image panel. For each failure count, the sequential reward is bounded by the sum of reward drops times the corresponding single-look powers. A nonnegative weighted sum of single-look rewards that covers this bound for every count also covers it for every mixture. The sum of the weights is a valid factor. We verified the inequalities with outward-rounded powers and integer arithmetic. Across all 165 three-look subsets, the largest certificate was 2.48199 for each of the two targets, compared with 2.8 in the unrestricted model. With all eleven looks it was 3.18830 at target 486 and 3.18059 at target 117. These bounds need not be attainable and apply to saved images under the stated free-look assumptions.

The three-look number follows from the lengths alone. Summing the reward drops with $g_i\pi_i\le G_1$ gives $H_d\le G_1\,[d-\sum_{i<d}g_{i+1}/g_i]$. On lengths 512, 4,608 and 5,632 this is $3-1392/5488-368/1392\approx2.48199$, the largest value over all three-look subsets. The drop from 2.8 therefore reflects the coarse grid. It does not measure the gap $\eta(\alpha,d)$ in the theorem.

### A different limit when the tolerated risk vanishes

Write $B_d(\alpha)=1+(d-1)(1-\alpha^{1/(d-1)})$ for the flexible-price factor. The fixed-risk theorem does not give a constant gap that holds at every risk level. Consider the stronger comparator $M$ that may select a single length at random and spend its risk unequally across lengths, with average risk at most $\alpha$ on each passing total. Both methods use the same grid. Let $R_d(\alpha)$ be the supremum of $H_d/M$ under linear prices over all panel sizes, targets, grids of size $d$ and mixtures of failing counts.

**Theorem.** For free intermediate decisions,

$$
\lim_{\alpha\to0^+}\inf_{d\ge2}\frac{R_d(\alpha)}{B_d(\alpha)}=1.
$$

In particular, at fixed $d$ this ratio of optimal savings $R_d(\alpha)$ approaches $d$ as the risk vanishes. Allowing the grid size to vary, its supremum grows like $\log(1/\alpha)$. The [proof](GROWING.md) takes the large-panel limit first for each risk and grid size. Different failing totals become distinguishable at different geometric scales. A single look can concentrate its error allowance on rare choices, but the total benefit of those choices is small relative to the sequential gain in the construction. This statement gives no rate for a fixed panel of 6,000 images or evidence of faster training.

## 6. A later target on a wider network

The most important limitation of the first five studies is their reliance on low accuracy thresholds. A [separate development study](../transferlab/PROTOCOL.md) used a six-convolution network with batch normalization and widths 32, 64 and 128. It trained on 18,000 CIFAR-10 images with a new 6,000-image panel and a separate secondary panel of 1,000. Three starts each ran for 1,200 updates. Every 100 steps starting at 300, we timed five forced validation paths. We checked the correctness of every permuted prediction against the direct order.

The rule required at least two hits and a modeled ceiling of at least 5% for deferred gathering at 1,536 images on both grids. All starts cleared 55% at the very first scheduled check on each grid. The [recorded outcomes](../transferlab/results/REPORT.md) therefore test opportunity at the selected checkpoints. There were no failures at which early rejection could have helped. The entire modeled difference came from small measured differences in completion price.

**Table 5.** CIFAR-10 development runs at a 55% target on the wider network

| Schedule | First check | Hits | Seconds per hit | Secondary accuracy | Deferred ceiling |
|---|---:|---:|---:|---:|---:|
| Every 100 steps | 300 | 3/3 | 16.314 | 61.60% | 0.0394% |
| Every 200 steps | 400 | 3/3 | 21.697 | 57.77% | 0.0296% |

**The development gate failed.** Seconds per hit reconstruct the selected direct checks and measured training increments. All three starts reached 71.23% to 72.08% panel accuracy at step 1,200. [Collection](../transferlab/results/NOTES.md) took 273.31 seconds including initialization, post-hit training and instrumentation. This experiment does not establish that the faster grid would win in independent training. We retired this variant without a confirmatory run.

**Could changing the target conceal a larger opportunity?** A [post hoc diagnostic](OPPORTUNITY.md) checks every integer passing count with a hit. Give every below-target check away for free and charge only for training and verification. On the sparse grid the maximum possible saving at these prices was 4.70% across all such targets. On the dense grid it was 9.37%. Both maxima occurred with just one hit in three starts.

For a retrospective control, keep only the union of the first-hit times from all starts. This is the smallest common subset that preserves their exact stopping times. It also leaves unsuccessful starts unsuccessful. Against this control the maxima fell to 2.02% on the sparse grid and 3.10% on the dense grid. These two maxima occurred at different targets with all three starts hitting. This control uses future information from three starts. Its role is to isolate the cost of redundant checks. A usable schedule would have to be learned on independent starts.

## 7. From the first hit to a schedule

A useful schedule would anticipate likely first hits using other starts. That changes the safety promise. The [prediction-set formulation](GRID.md) bounds the probability of skipping a first hit among exchangeable starts with a hit. It does not protect each fixed trajectory. The [closest statistical methods](GRID_PRIOR.md) already cover randomized frequency rules and histogram constraints.

There is a second decision beyond how often to skip each checkpoint. Omissions can be correlated. For fixed skip probabilities and a worst case in which the first passing check is the only one, using a single uniform draw for the entire schedule minimizes expected cost per verified hit. If the first hit is skipped, a later retained check incurs work. The joint probability of these two events is at least the positive part of the earlier skip probability minus the later one. A shared uniform draw attains all these lower bounds at once. If targets persist, independent draws may instead give more chances for recovery.

We use this observation to [optimize the ratio directly](COUPLED.md). An independent linear program over explicit schedules agreed in 80 small comparisons. A [descriptive replay](SCHEDULE.md) used 64 earlier starts for calibration and 144 later starts from the two replications. One schedule protected every time already seen in calibration and allocated the omission budget to earlier unseen times first. Under no recovery, expected checks per hit fell by 1.96% and 2.00% in the residual cells but rose by 0.44% and 0.45% in the plain cells. These are counts under a hypothetical continuation. They exclude training costs, and some empirical miss fractions exceeded 1%. The method needs an independent evaluation before deployment.

## 8. Implications and next tests

For the plain workload, packed full validation is a practical reference. For workloads with many below-target checks, a simple two-look policy deserves direct comparison before adopting a more elaborate adaptive rule. Fewer images alone gave an unreliable estimate of elapsed time.

The same panels and twelve calibration trajectories informed successive studies. On the secondary panel, accuracy in the last plain experiment averaged only 7.97% and 1.88%. These experiments establish neither faster learning nor competitive accuracy. They measure short runs on one device with resident inputs. The observed savings may not repay policy development, survive different memory limits or persist when validation is infrequent.

The residual comparison also needs a stronger full control. A [synthetic factorial experiment](CONTROL.md) measured 30 updates and three full validations per attempt. Packing AdamW and evaluating the entire panel in one batch reduced that clock by 6.80% and 7.47% across the two head widths. A [separate check](BACKEND.md) found smaller validation gains on the CPU than on the integrated GPU. Neither experiment used real stopping decisions. Applying either percentage as a correction to historical timings would mix different workloads.

The next comparison should identify a schedule from independent trajectories, retain equally fast full checks and use a second device. A screen needs enough failed checks to offset both synchronization and reordering. Any claim about missed hits must charge the cost of recovering or failing through the horizon. The [proposed next study](NEXT.md) separates these questions from the retired one-look variant.

## Reproducibility

The PDF includes four technical appendices covering [sequential comparison](SPENDING.md), [linear prices at fixed risk](LINEAR.md), [the vanishing-risk limit](GROWING.md) and [randomized lengths and recovery](THEORY.md).

This AI-assisted research draft synthesizes five closed timing experiments. The later development series and synthetic diagnostics are separate. It has not undergone external peer review. The links below pair each design with the original attempt records and offline replay instructions.

**Table 6.** Attempts and failures in the five paired timing experiments

| Study | Attempts | Failed attempts | Evidence |
|---|---:|---:|---|
| [Late start](../late/PROTOCOL.md) | 128 | 4 | [Records](../late/results/attempts.jsonl) · [Replay](../late/README.md) |
| [GPU synchronization](../syncstudy/PROTOCOL.md) | 432 | 7 | [Records](../syncstudy/results/attempts.jsonl) · [Replay](../syncstudy/README.md) |
| [Adaptive reads](../readcost/PROTOCOL.md) | 256 | 16 | [Records](../readcost/results/attempts.jsonl) · [Replay](../readcost/README.md) |
| [Residual replication](../replicate/PROTOCOL.md) | 432 | 138 | [Records](../replicate/results/attempts.jsonl) · [Replay](../replicate/PROTOCOL.md#reproduction) |
| [Plain systems comparison](../plaincheck/PROTOCOL.md) | 432 | 0 | [Records](../plaincheck/results/attempts.jsonl) · [Replay](../plaincheck/PROTOCOL.md#reproduction) |

Use the [recorded environment](../late/calibration/session.json) and each study's module path. Replay reconstructs decisions, checks the records and recomputes uncertainty without training or image archives. Write to a fresh directory and compare the regenerated reports and numerical summaries with the released files. Replaying a recorded clock verifies the arithmetic. Measuring new clocks requires a separate experiment.
