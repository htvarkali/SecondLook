# Should the count choose the next validation read?

Probe 5 | adaptive | 1

This is a post hoc, offline prediction on [released paths](../syncstudy/results/REPORT.md), written before running the [probe 5 driver](../syncstudy/adaptive.py). It proposes no new training, timing or retuning. Those paths and the realized results of the two-look screen were already public, so the forecast is not blind.

## Prediction

At the primary prices, h = 250 and R = 6,000 image equivalents, I predict:

- **noisy100:** adaptive minus the strongest of the four controls is at most 0.000001.
- **tiny200:** that margin exceeds 0.000001.
- **Joint decision — fail.**

The adaptive method must use the [eleven-look mixture](../late/diagnostic.json), prefixes 512 through 5,632. Its cutoffs are tighter than some control cutoffs:

| Task | Look | Mixture components | Control |
|---|---:|---:|---:|
| noisy100 | 2,560 | 178 | pair 181 |
| noisy100 | 3,584 | 260 | one 265 |
| noisy100 | 4,096 | 302 | pair 305 |
| tiny200 | 2,560 | 35 | pair 37 |
| tiny200 | 3,584 | 54 | one 57 |
| tiny200 | 4,096 | 64 | pair 64 |

So adaptive does not contain One or Pair and can lose to them. I expect this loss, plus a prior fitted on only 18 development checks, to outweigh state-dependent jumps on noisy100. Tiny has 37 development checks and smaller gaps at 4,096. I expect jumps to pay there. This is a judgment, not a calculation.

A noisy100 margin above 0.000001 or a tiny200 margin at or below it refutes the corresponding forecast, even if the joint verdict agrees.

**Rival — joint pass.** The margin exceeds 0.000001 on both tasks because choosing the next look from the count saves enough reads and images to repay the tighter cutoffs.

## Controls and fixed inputs

| Policy | Rule |
|---|---|
| Full late | Finish every panel. Net score is zero. |
| One | At 3,584 reject counts of 265 or less (noisy100) or 57 or less (tiny200). |
| Pair | At 2,560 reject 181 or less, or 37 or less. Inspect 4,096 only for 182–201 or 38–44. Reject there at 305 or less, or 64 or less. |
| Fixed | In each component, the best of all 2,048 look subsets on development, with the smallest mask on ties and the same impossible-rejection bypass. |

All policies use the 6,000-image panel, targets 486 and 117, and the same 36 fast trajectories per task. Twin runs are excluded. Fixed and Adaptive use the same component cutoffs and integer mixing weights. Both are selected on the six [development paths](../late/calibration/paths.jsonl) per task, from the late start through the first hit or horizon, then frozen. Ties and unseen states follow [the design](../syncstudy/ADAPTIVE.md). Each score is expected failure images omitted minus h times net extra reads minus R times missed hits, averaged over uniform image orders.

## Exact decision

The probe passes only if Adaptive exceeds Full late, One, Pair and Fixed, each by more than 0.000001 image equivalents in aggregate, on both tasks at h = 250 and R = 6,000. Otherwise it fails. Report all margins. The other prices, h = 0, 125 and 500 at R = 6,000 and R = 250 and 12,000 at h = 250, are sensitivity checks and never replace the primary result. Run twice with identical output bytes before evidence review.

## Theory check

Inspection of [the two-boundary argument](../syncstudy/WINDOW.md), [the optimizer](../syncstudy/jump.py), [the subset enumerator](../syncstudy/subsets.py) and the driver found no material error in read accounting, tie order or the crossing certificate. A rejection by either selective policy lies inside its component's full-grid crossing event, so the certified mixture bound of 1% still applies per start. Exact risk values and agreement between enumeration and individual evaluation are checked by the driver at run time. Neither they nor the tests were executed for this proposal.

## Limitations

The optimality result holds only for the fitted development prior, count-only observations and a common fee. It ignores information from earlier checkpoints. The evaluation reuses 36 starts per task from one small CNN, one fixed training-split panel, one device and low targets. The model omits setup, dispatch, batch shape, saturation, scheduling and recovery after a missed hit. A tiny positive margin has no practical meaning, and there is no uncertainty interval or multiplicity adjustment.

A pass would only motivate a new protocol with a frozen policy, independent starts and an optimized full control. It would not show a speedup. The [timed comparison](../syncstudy/FINDINGS.md) failed jointly and that decision stands.
