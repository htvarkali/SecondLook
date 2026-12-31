# Does one number predict when a partial check saves time?

Design for a synthetic diagnostic. Freeze and publish the prices, policies and predictions before collecting evaluation timings. Preserve every result, including any failure. This document alone does not establish that a phase has run.

**Status.** Synthetic timing diagnostic. Random weights, random images and failure counts replayed from closed studies. Nothing is trained to a target, no training cohort is opened and no result here says anything about model quality. One Apple M1 with 8 GB. The CPU cell is a second price regime on the same computer, not a second device.

## Question

A look at part of a panel costs time. The device must finish, the host reads the bits and the rest of the panel becomes a separate batch. A theorem says that a screen whose looks are fixed in advance can save time only if one look does. The condition is that the price of a look is below its expected saving. Let $\varphi$ be the share of failing candidates, $\pi(n)$ the power of the test after $n$ of $N$ items, averaged over failing candidates, and $t(m)$ the time to score and read a chunk of $m$ items. Then
$$
r(n)=t(n)+t(N-n)-t(N),\qquad \rho=\min_n\frac{r(n)}{\varphi\,\pi(n)\,t(N-n)},
$$
For positive denominators, $\rho<1$ means a single look saves time when only correct stops earn credit. Direct timings and policy selection also include the time avoided by any mistaken rejection. We report these misses separately. A second split from $m$ to $n$ can cost $t(n-m)+t(N-n)-t(N-m)$, possibly negative. The common nonnegative price in the theoretical bound need not describe that split. This diagnostic evaluates predictions under a chunk cost model. We test whether prices measured beforehand and counts from an **earlier** session predict the sign and size of the saving on counts from a **later** session.

**What is blind and what is not.** The evaluation timings do not exist yet. The evaluation counts do. They come from closed, public studies that we had already analysed, so we knew roughly how often and how badly those candidates fail. The code computes every cell prediction from calibration counts and prices alone. The predictions for whole loops do use the evaluation schedules and test only the prices. We chose the networks to spread the price of a look, before timing any of these cells. While building the code we saw chunk times from short trial runs with synthetic counts on a busy machine. No prediction for a real cell was computed before the frozen one.

## Fixed quantities

* Panel of $N=6000$ random $32\times32$ RGB images. Risk $\alpha=0.01$ for every passing count. Lengths $512,1024,\ldots,5632$.
* Six networks with random weights on MPS. Three plain CNNs with channels 6-8-16, 12-16-32 and 24-32-64. A residual CNN with 24-32-64 and a wide one with 48-64-128. A transformer with patches of 8, width 96, two blocks and four heads. The smallest CNN runs again on the CPU with four threads and counts as a seventh.
* Four count streams. Each takes all full counts, failing and passing, from the full-validation arm of a closed study. The bar is 486 on noisy CIFAR-100 with 100 outputs and 117 on Tiny ImageNet with 200 outputs.

| Stream | Calibration counts | Evaluation counts |
|---|---|---|
| Plain CNN, each task | `readcost`, plain, arm full | `plaincheck`, arm packed |
| Residual CNN, each task | `readcost`, residual, arm full | `replicate`, arm full |

Every network meets every stream, which gives 28 cells. The networks set the price of a look relative to scoring. The streams set how badly candidates fail.

## Phase 1. Prices and predictions

Chunks of all 23 needed sizes are timed in random order, 12 repetitions after warm-up. A path costs the sum of its chunks. From calibration counts and mean prices we fix for each cell

* **single**, the best one-look screen with a deterministic cutoff,
* **adaptive**, a screen with a compulsory first look that may then reject, complete or jump to any later length. A dynamic program minimizes the mean time plus a penalty on the risk at the bar, and bisection picks the smallest penalty that keeps the numerically computed risk at or below 1%. It may reject only at counts $x\le n(T+1)/(N+1)$, where the risk is largest at the bar $T$. We also compute the risk numerically at every passing count. The result is deterministic and need not be the best adaptive screen. It can lose to a single look.
* **images only**, the one-look screen that would be best if time were proportional to images scored,
* predicted percent saving of each arm against one full batch, with a 95% interval from resampling calibration starts, price repetitions and evaluation paths,
* two rules. The **sign rule** uses the best single look if its predicted saving is positive and evaluates in full otherwise. The **cautious rule** asks for an interval above zero.

## Phase 2. Evaluation

Each cell evaluates 160 checks drawn with replacement from its evaluation stream. Prefix counts are drawn once per check from the exact hypergeometric law and shared by all arms. The four arms run back to back in random order and are timed separately, from the first dispatch to the last host read. Cells are visited in random order, in two halves, each after one untimed full pass. Afterwards the prices are measured again.

## Whole loops and late starts

For the plain and the residual network we also replay complete runs, 36 per stream, with the recorded schedule of updates and checks. Six arms run back to back in random order. The clock covers creating the network and optimizer, all updates on random images and all checks. As in the recorded studies the plain network uses a packed AdamW and the residual network the stock one. The panel is permuted once beforehand. A screen that rejects a recorded passing check ends the attempt and is counted as a miss. Full checks. The frozen single and adaptive screens. **Late, hindsight** drops every check before the earliest recorded hit of the evaluation stream. **Late, prior** starts at the earliest hit of the calibration stream. **Late, hindsight, with the adaptive screen.** The recorded studies cannot say what a skipped check saves inside the loop. This part measures it. When a late start passes over a recorded hit, the continuation is unknown. We time the favorable case, a hit at the first late check, and compute the unfavorable one, no hit until the budget ends.

## Declared analysis

Savings are $100(1-\text{total arm time}/\text{total full time})$ with 95% intervals from resampling checks, or starts for whole loops.

* **P1, sign.** Among cell and arm pairs, for single and adaptive, whose prediction interval excludes zero, the measured sign agrees in at least 90%. Informative only if at least four pairs are predicted to lose and four to save. Otherwise P1 is inconclusive regardless of the agreement fraction.
* **P2, size.** The slope of measured on predicted saving over all 56 pairs is between 0.8 and 1.2 and the median absolute error is at most three points.
* **P3, decisions.** In the arithmetic mean of the cell time ratios relative to full, the sign rule takes no more time than the best of never screening, always using the single screen and always using the images-only screen. We report the cautious rule beside it. An offline replay of the recorded sessions, which include the evaluation counts, had favoured the sign rule. Its mean regret over a grid of prices was 0.10 points against 0.79.
* **L1.** On both residual streams the adaptive screen takes less time than the hindsight late start, with a paired interval that excludes zero. Archived times and a synthetic price for one check already pointed this way.
* **L2.** On both residual streams adding the screen to the hindsight late start saves time, with a paired interval that excludes zero.

P1 counts an arm as predicted to lose or save only if its interval excludes zero. Price repetitions are resampled as whole passes. Every cell and every check is reported. Nothing is repeated or dropped because of its result. A technical failure stops the phase and is reported. We start a phase only when no other program is using the GPU, and log the system load. If any price moves by more than 10% between the two price measurements we say so and keep the cell. We also split each error into the part that remains when the realized paths are priced with the phase 1 prices and the part due to the change in counts.

## Limits

The networks are untrained, so the timing covers inference and host reads, not learning. Replayed counts assume that a prefix of a uniformly ordered panel behaves like a hypergeometric sample. Additive prices ignore interactions between chunks. The streams come from two tasks and one laptop.
