# Can an accuracy target disappear during successful optimization?

**Yes, over the measured intervals.** A threshold crossed on one validation panel often failed to show a matching reversal on the other. The [original decision rule](PROTOCOL.md) failed. The distinction matters for using a cheap first-hit log to certify a monitoring schedule.

[Design and approvals](README.md) · [Full report](results/REPORT.md) · [Data and reproduction](REPRODUCE.md) · [Independent reviews](https://github.com/htvarkali/curvature-research/issues/27)

## Two different observations

The [secondary scan](results/events.jsonl) selected the threshold with the most status changes on A, breaking ties toward the lower threshold. The two examples below were selected for illustration after analysis. A change is a crossing in either direction. It need not satisfy the primary requirement of a drop of at least ten correct predictions on each panel.

![Two training trajectories and their secondary threshold crossings](examples.png)

- On CIFAR-100, seed 86012 changed sides of 7.6% seven times on A and five on B. Training loss fell across **all 16 measured intervals**.
- On CIFAR-10, seed 85009 changed sides of 31.4% seven times on each panel, with only partly overlapping crossing times. Training loss fell across 12 intervals.
- No run in the secondary scan combined seven changes on both panels at the A-selected threshold with a training-loss decrease at every observed interval.

The [proof](../notes/validation/QUADRATIC.md) uses a constructed system. A finite trace cannot establish its worst-case complexity result. The measured losses also say nothing about unobserved updates. Recreate the figure with `PYTHONPATH=crossings:notes/validation python -B crossings/examples.py --out examples.png` from the repository root.

## How common is the stricter paired event?

Two small CNNs trained on 3,200 images per dataset, with 16 initializations per architecture and 17 checks per run. Validation panels A and B each used another 1,000 images. All images came from official training splits.

| Study | Result | Interpretation |
|---|---|---|
| [Original panels](results/REPORT.md) | 37 of 64 starts qualified on A. Four also met the rule on B. All four later recovered on both panels. | The target was chosen on A. The rule required four confirmations in each of at least three cells. Zero cells met that threshold. |
| [Balanced image reassignments](results/RESPLIT.md) | 0 of 256 allocations met the joint rule. CIFAR-10 residual had at least four confirmations in 192 draws. | A sensitivity analysis conditional on these images and weights. No additional training starts. |
| [Fixed targets](results/REPORT.md) | At 8% on CIFAR-100 residual A only four starts reached the target. One later fell below it. | A temporary validation win can affect fixed targets even when the stricter paired criterion fails. |

## Can this change the schedule decision?

**One missed observation can change the answer.** At 40% on the plain CIFAR-10 network, revealing a later miss from seed 84009 overturns a rival schedule’s apparent advantage on A. The [four-schedule calculation](results/WITNESS.md) identifies both minimum sets of disclosures. Panel B has only one hit at this target, at the final checkpoint.

The [exploratory map](results/MAP.md) considered all positive integer thresholds out of 1,000 at every common nonnegative price ratio. Under the original split, no cell and target required observations outside the next-support checks on both panels at a common price. Under [reassignment](RESPLIT_PLAN.md), we checked only the prespecified targets at the measured prices. The exception occurred at 8% on CIFAR-100 residual in four draws, numbered 75, 83, 101 and 214 from zero. The [draw records](results/draws.jsonl) show the dependence on the choice of images.

## Does optimizing full histories beat simple monitoring?

The [exploratory transfer comparison](results/TRANSFER.md) fit on 15 starts on A and applied each schedule to the held start on B. The largest cost gap relative to assuming persistent success coincided with one additional detection on CIFAR-100 residual. In that cell the best periodic rule matched the full-history optimizer. Checking every second interval cost less in the CIFAR-10 plain cell. The full-history rule therefore has no consistent advantage over simple controls here.

The 64 complete trajectories took 142.653 seconds of measured within-run wall time, including 60.977 seconds of optimizer updates. The separate loading time was 2.083 seconds. No competing schedule was timed live in this experiment. The previous [Letter and ISOLET timing study](../pace/results/REPORT.md) still fails its joint speed criterion.

A stronger practical test needs a frozen monitoring policy, new starts and new validation images, a competitive fixed rule, and a live comparison including the cost of collecting and restoring training states. See the [research plan](../PLAN.md).
