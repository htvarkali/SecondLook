# Choosing when to read the GPU

**Status.** This is the design for offline probe 5, written alongside the live experiment. Two roles must first approve a concrete prediction in [the research queue](../frontiers/NEXT.md). The timed comparison retains its original decision regardless of this follow-up. No new training or test-set evaluation.

## What would count as progress?

The [measured screen](PROTOCOL.md) may inspect 2,560 images, buy a second decision at 4,096, or finish directly. Would it help to choose **how far to jump**, given the number correct so far? A weak comparison would force the alternative to check every batch. Instead we search all 2,048 masks on the same eleven batch boundaries for each component of the [earlier certified mixture](../late/diagnostic.json).

* Fit on all checks from each of the six [development paths](../late/calibration/paths.jsonl) per task, starting at its fixed late start and ending at the first qualifying check or horizon. Use each retained checkpoint once. This is a prior over checkpoints, so longer paths receive more weight.
* Evaluate only on the 36 **fast** trajectories per task in the [released experiment](results/REPORT.md). Condition on their observed full counts and average over a fresh uniform image ordering. Count a qualifying checkpoint only once. The twin is a repeat for noise estimation. These paths are already known when the question goes to review.
* In each mixture component, keep the certified rejection thresholds fixed. Draw the component independently of the predictions and use the original integer weights. [Exact string counting](../late/optimizer.py) must certify the weighted full-grid risk at the target at or below 1%. Any rejection allowed here implies a crossing somewhere on that component's full grid. This argument remains valid for a policy whose rejection probability itself need not be monotone.
* Score each policy by expected **failure images omitted − h × extra reads − R × missed hits**. Count all scoring reads, then subtract one per checkpoint because full late needs a final read too. For example, rejecting on the first prefix costs zero extra reads. This differs from the original development heuristic, which charged every intermediate look. Count no image savings for rejecting a passing check. The primary prices are h = 250 and R = 6,000 image equivalents. These are design choices. R approximates one full panel and does not include future training. Repeat with h = 0, 125, 500 holding R fixed and R = 250, 12,000 holding h fixed. Never substitute a secondary price for the primary one.

## Comparators and decision

| Policy | Choice at each checkpoint |
|---|---|
| Full late | Finish all images, with net score zero. |
| One | Apply the deployed 3,584 rule. |
| Pair | Apply the deployed conditional 2,560 and 4,096 rule. |
| Fixed | Select the highest-scoring development mask in each component. Reject at its first eligible selected look. Finish immediately when the count exceeds all remaining selected cutoffs. Disabled cutoffs are omitted, so several masks can be equivalent. The empty mask is allowed. |
| Adaptive | Optimize the next prefix, eligible rejection or full completion by backward induction in each component. The next prefix can depend on the current count. |

Select separately for every price on development only. Use the smallest maximizing mask and the latest maximizing action in [the stated order](WINDOW.md). In numerical ties the code compares float64 values as computed. Absent development states go directly to full verification. The policy table is frozen before evaluating on released controls. The first prefix can be disabled entirely. A disabled rejection threshold on the full grid still permits an informative observation by the adaptive method.

The adaptive projection passes only if it exceeds **all four** alternative scores on **each** task by more than 0.000001 image equivalents in aggregate at the primary prices. This tolerance resolves numerical ties. It is not a practical effect threshold. A tiny positive difference would be weak grounds for further systems work. Also report the margin and every sensitivity. There is no multiplicity-adjusted significance claim.

[The optimizer](jump.py) works with unnormalized values and backwards hypergeometric transitions. [A batched enumerator](subsets.py) computes all fixed masks, then independently compares the selected row against an individual-policy evaluation. [The driver](adaptive.py) writes the component masks or initial adaptive lengths in safe/other order in probe.csv. Bit zero selects the earliest read. Initial length zero means finish directly. NOTE.md reports aggregate net scores. The isolated workflow runs the computation twice, verifies identical output bytes and requests two evidence reviews.

## Why separate this from speed?

The model omits setup, policy dispatch, saturation, batch shape, device scheduling and the actual path after a missed hit. It uses a common fee and an additive cost per image. Reusing the same random ordering on successive passive checks does not affect a sum of expectations on fixed paths. It can affect actual recovery behavior. A favorable model comparison would still need a new live protocol and an optimized full control. A failed comparison argues against spending more on this menu.

The [two-boundary proof](WINDOW.md) allows a nonnegative cost for each pair of stages. The executable uses one common fee. Its latest-maximizer tie rule differs from the equally optimal strict-gain convention in the introductory two-read example. Exhaustive tests on small ordered panels include priors with gaps. These tests check specific cases and do not prove that floating-point choices always equal exact maximizers.

## Closest established ideas

Variable sample sizes and a cost per stage appear in [Bartroff's multistage tests](https://arxiv.org/abs/0712.0721). [Ekström and Wang](https://doi.org/10.1051/ps/2022005) study Bayesian sequential boundaries for composite hypotheses. [Kato and Nakagawa](https://arxiv.org/abs/2604.06116) address sequential finite-population audits. [Arviv et al.](https://arxiv.org/abs/2607.08522) address sequential model evaluation, and [Asyncval](https://arxiv.org/abs/2202.12510) tackles the systems cost by asynchronous validation. See also [the earlier comparison](../late/RELATED.md).

The narrower claim to challenge is the pair of decision boundaries under a fixed crossing certificate, finite-panel sampling, selective read costs and a missed-hit penalty. The present derivation does not establish historical priority or an improvement over all prior policies.
