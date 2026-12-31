# Recorded studies, late starts and negative results

Every number here comes from closed records in this repository. No new training data enter these comparisons. The first five studies trained networks. Their designs and decision rules were fixed before each session.

## Workloads

Each task used three disjoint, class-balanced subsets of its training archive. We trained on 12,000 images, checked a fixed panel of 6,000 and audited final accuracy on 2,000 others. CIFAR-100 received fixed Gaussian pixel noise with standard deviation 32. Tiny ImageNet was reduced to 32 × 32. The official evaluation sets stayed closed. Six development runs per task set the bar and the first check. The bar was 486 correct answers of 6,000 on noisy CIFAR-100, with checks from update 140, and 117 on Tiny ImageNet, from update 100. The main arms checked every ten updates until the first pass or update 240. The first two studies also included an exploratory arm with checks every 20 updates. These are early targets for small networks.

The plain network has three stride-two convolutions with 24, 32 and 64 channels. The residual network adds a two-convolution block at the last two widths. A start fixes the initialization and the order of minibatches. Every policy trained from scratch on each start, in balanced order. Time per verified hit is total time, including failed starts, divided by the number of hits.

## Five live comparisons

The first two studies used the within-start mean of two full arms. All later studies used a single full comparator. Optimizations differed by study. The final packed comparator changed both the optimizer and the maximum validation batch size, from 512 to 6,000.

**Table 1.** Percent of time per verified hit saved by screens and by other changes. Brackets are nominal 97.5% paired bootstrap intervals over starts. No study met its preset criterion on both tasks.

| Comparison | Starts per task | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|---:|
| [One look vs original full check](../late/results/REPORT.md), plain | 16 | 4.86 [−8.28, 16.60] | 6.50 [0.48, 12.07] |
| [Two looks vs optimized full check](../syncstudy/results/REPORT.md), plain | 36 | −1.65 [−11.18, 6.73] | 8.59 [−2.04, 17.49] |
| [Joint screen vs optimized full check](../readcost/results/REPORT.md), plain | 24 | −14.52 [−42.00, 2.01] | 7.47 [1.45, 12.57] |
| Same, residual, exploratory | 8 | 16.81 [10.12, 23.00] | 13.13 [9.80, 15.91] |
| [Joint screen vs optimized full check](../replicate/results/REPORT.md), residual | 36 | 15.13 [12.61, 17.68] | 21.78 [19.58, 23.87] |
| Two looks vs optimized full check, residual | 36 | 13.73 [10.73, 16.67] | 19.85 [17.05, 22.28] |
| [Larger batch and packed optimizer vs optimized full check](../plaincheck/results/REPORT.md), plain | 36 | 4.48 [2.60, 6.36] | 6.03 [4.30, 7.73] |
| Fixed-order screen vs packed full, plain | 36 | −1.33 [−6.52, 2.61] | 2.52 [−0.55, 5.51] |
| Fresh one-look screen vs packed full, plain | 36 | −0.74 [−3.19, 1.75] | 0.56 [−1.48, 2.33] |
| History screen vs packed full, plain | 36 | 0.11 [−2.71, 2.76] | −0.22 [−3.92, 2.50] |

The residual replication produced 17 hits on Tiny ImageNet where its protocol required 18, so its primary test failed despite the large savings. In the last study the packed implementation saved more relative to stock than any screen added relative to packed full. A sixth study on a wider network was closed after three starts, because all of them passed at the first check.

**Fidelity.** In the residual replication and the last plain study all policies agreed within each start on success, stopping update and secondary accuracy. No first pass was rejected, and 27,093,408 comparisons of overlapping correctness indicators showed no conflict. This checks repeated predictions, without establishing the 1% risk cap.

## Would a later start have been better?

The full-validation arm of these studies already starts late, at a time chosen on development runs. A still later start avoids checks that cannot pass yet. It requires no additional read for a split. We bound its effect for a start chosen on the **earlier** residual session and evaluated on the **later** one. If a recorded hit falls before the new start, the continuation was never observed. The favorable bound assumes that the run passes at the new first check, the unfavorable one that it never passes again and trains to the budget.

**Table 2.** Percent of time per verified hit saved by later starts on the residual replication, with a check priced at 57 ms and an update at 3.4 ms.

| Policy | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|
| Latest start that loses no hit, chosen in hindsight | 10.0 | 14.3 |
| Prior start at update 190 or 160 | −9.6 to 22.2 | −1.0 to 20.6 |
| Recorded hits that this start passes over | 7 of 32 | 3 of 17 |
| Best start in hindsight if passes always persist | 24.9 | 41.4 |
| Joint screen, measured | 15.1 | 21.8 |

Under the stated prices the largest modeled saving from skipping only checks before the first observed hit is smaller than the measured joint saving. The optimal delay could reverse this comparison if passes persist. The two quantities use different clocks. Both plain workloads have a recorded hit at the first scheduled check, so every strictly later grid start omits at least one first hit.

**Do passes persist?** Two older studies recorded every scheduled check after the first pass. The very next check passed in 82% of 192 Letter runs and 41% of 101 ISOLET runs with a following check, and in 25% to 75% of runs in eight small CIFAR cells defined by four task and model pairs and two retrospective thresholds each. While accuracy was still rising, a delayed start nevertheless verified nearly every run that had passed before. On ISOLET, where accuracy had levelled off, across all 123 hits, starts in the upper half of the recorded passing times lost 11% to 41% of them.

The delayed-start comparisons use archived first hits and hypothetical prices. The [recovery analysis](recovery/README.md) discusses identification under missing continuations. The [archive replay](price/archive.py) reconstructs the intervals in the table using the assumed update and validation costs.

## Forecasts that failed

* In the [synthetic pilot](overlap/README.md), delaying the first check could eliminate opportunities for the screen. Ten of twelve predicted savings missed their tolerance, with the wrong direction in three. Mean measured times exceeded forecasts by 7.28% to 25.85% across all 14 conditions including the controls. Component prices varied across measurements. The pilot could not isolate the source of the error.
* In a [chronological replay](predict/README.md) using target-session workloads and earlier prices, a forecasting rule abstained on all six plain contrasts. Its ten correct residual calls came from two tasks in one session. Intervals using earlier counts missed all three eligible Tiny ImageNet results.

## Accounting across the five studies

**Table 3.** Timed training attempts. A failed attempt reached the end of the budget without a hit.

| Study | Attempts | Failed attempts | Evidence |
|---|---:|---:|---|
| [Late start](../late/PROTOCOL.md) | 128 | 4 | [Records](../late/results/attempts.jsonl) · [Replay](../late/README.md) |
| [GPU synchronization](../syncstudy/PROTOCOL.md) | 432 | 7 | [Records](../syncstudy/results/attempts.jsonl) · [Replay](../syncstudy/README.md) |
| [Adaptive reads](../readcost/PROTOCOL.md) | 256 | 16 | [Records](../readcost/results/attempts.jsonl) · [Replay](../readcost/README.md) |
| [Residual replication](../replicate/PROTOCOL.md) | 432 | 138 | [Records](../replicate/results/attempts.jsonl) · [Replay](../replicate/PROTOCOL.md#reproduction) |
| [Plain systems comparison](../plaincheck/PROTOCOL.md) | 432 | 0 | [Records](../plaincheck/results/attempts.jsonl) · [Replay](../plaincheck/PROTOCOL.md#reproduction) |

Use the [recorded environment](../late/calibration/session.json) and each study's module path. Replay reconstructs decisions, checks the records and recomputes uncertainty without training or image archives. Write to a fresh directory and compare the regenerated reports and numerical summaries with the released files. Replaying a recorded clock verifies the arithmetic. Measuring new clocks requires a separate experiment.
