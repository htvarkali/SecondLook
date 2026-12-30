# A late start beat the screen on observed time

**The joint test failed.** Three-stage screening cut the observed time per verified success against frequent full evaluation in all four settings. Three passed the prespecified criterion. The residual network on CIFAR-100 had only two successes in 16 starts. In that setting 2,282 of 20,000 paired resamples contained no successes, so the prespecified lower endpoint was negative infinity.

[Design](PROTOCOL.md) · [Code and reproduction](README.md) · [Full analysis](results/REPORT.md) · [Raw attempts](results/attempts.jsonl) · [Review record](https://github.com/htvarkali/curvature-research/issues/27)

![Wall time savings and lost or delayed detections for the four paired settings](graphics/compare.png)

## Which shortcut worked?

The late-start policy uses a different first check for each setting, learned from earlier trajectories. It begins after 60, 70, 90 or 150 updates respectively and checks every ten updates thereafter. Historical fitting was provided for free. In this cohort no dense hit came earlier than the corresponding first check. These late starts therefore reproduced every stopping time, success flag and secondary score. They had lower observed costs than three-stage screening in all four settings. The descriptive paired intervals for the screen versus late start all include zero.

| Setting | Hits per 16 for all three | Full every ten updates | Three looks | Late start | Screen savings vs full |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 16 | 727 ms | 509 ms | 422 ms | 29.91% |
| CIFAR-10 residual | 16 | 1,752 ms | 1,056 ms | 1,000 ms | 39.72% |
| CIFAR-100 plain | 16 | 1,403 ms | 1,051 ms | 939 ms | 25.11% |
| CIFAR-100 residual | 2 | 22,345 ms | 11,350 ms | 9,936 ms | 49.20% |

Costs divide all time, including failed starts, by the number of detections. The full reference averages paired costs for identical dense controls. Savings use unrounded times. The single-look screen was faster than the three-look screen on 24 of 64 starts. Every interval for three looks versus one look included zero. No superiority over these alternatives is established.

## Where the time went

Pooled totals are descriptive and give more weight to expensive settings. The original decision uses separate cells. Each row below sums 64 starts, except that the repeated control uses the mean of its two totals.

| Policy | Total seconds | Validation seconds | Validation images | Updates | Hits | Stops matching dense |
|---|---:|---:|---:|---:|---:|---:|
| Full, mean | 106.796 | 69.421 | 5,976,000 | 7,470 | 50 | 64 |
| Three looks | 64.558 | 26.120 | 1,800,320 | 7,470 | 50 | 64 |
| One look | 66.829 | 30.392 | 2,369,408 | 7,470 | 50 | 64 |
| One cached order | 60.496 | 23.870 | 1,771,776 | 7,470 | 50 | 64 |
| Two cached orders | 59.538 | 23.983 | 1,740,352 | 7,470 | 50 | 64 |
| Late start | 57.656 | 19.158 | 1,752,000 | 7,470 | 50 | 64 |
| Periodic | 49.893 | 10.279 | 816,000 | 7,860 | 47 | 39 |

The late start saved 46.0% of total measured time relative to the pooled dense reference and 10.7% relative to three looks. The three-look policy saved 39.6% versus the full reference. The recorded update time for three looks was 36.87 s, compared with 36.77 s on average for the dense controls. Validation explains the gain. The periodic policy was fastest overall, but delayed 22 of 47 common successes and lost three more. Applications that care about first hits cannot treat these stops as equivalent.

## What transfers?

The design excluded the earlier 5,200 images from each task and held the training method fixed. The secondary scores agree at equal stops. Both tasks are small-image classification, both models are small CNNs and only one device was timed. There are 8,000 validation images for 3,200 training images. Training stops after at most 160 updates at modest targets of 30% or 8%. These observations say little about fully converged models. They provide no evidence that paying for curvature made optimization faster.

The screen has a conditional [first-hit risk guarantee](SCREEN.md) on a passive, order-invariant prediction path. A late start has no such pathwise guarantee. It could miss earlier hits if training improved. The [proposed rank calculation](RANK.md) quantifies one way to guard against earlier successes using separate calibration paths. Testing this difference requires new conditions chosen before collection. A realistic follow-up should fix the late rule on source paths, shift the learning rate or architecture on unseen starts, lower the monitoring burden and require both acceptable first-hit risk and faster time. An improvement over deliberately expensive dense evaluation alone is insufficient.

The [screening rule](RELATED.md) and [count update](BOUNDARY_PRIOR.md) have close precedents. The [new proof candidates](order/README.md) concern the order of missed opportunities. The measured run usually ends before future opportunities are observable. Neither priority nor practical impact of the proofs follows from this benchmark.

## Verification

From the repository root, run the [complete replay](README.md) first. Then run `python -B trial/independent.py trial/results` for a separate standard-library recomputation of primary intervals, timing gates and pooled comparisons. The last group prints the one-look win count and total update times from the raw receipts. It reads the archived integrity result and leaves the prediction-bit audit to the full replay. [Chart instructions](graphics/USAGE.md) and [proposed sensitivity test](TRANSFER.md) are separate.
