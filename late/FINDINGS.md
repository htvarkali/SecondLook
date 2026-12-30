# When can screening beat a late start?

**Tiny ImageNet passed. Noisy CIFAR-100 did not.** The predeclared joint claim failed. A screen that stopped after 3,584 images on sufficiently weak checkpoints agreed with both full late-start controls on every detection, stop and secondary count across 32 starts. Checking half as often cost less on both tasks and delayed 16 detections. The best choice depends on whether the first qualifying late checkpoint matters.

[Protocol](PROTOCOL.md) · [Measured times and intervals](results/REPORT.md) · [Offline replay](README.md) · [Proof](OPTIMAL.md) · [Limit](THEORY.md) · [Prior work](RELATED.md)

## Measured results

All 128 attempts count, including one failed start in each Tiny ImageNet arm. Time per detection includes the cost of failures. The reference averages the two late controls within seed. Intervals come from 20,000 paired seed resamples per task. A positive lower endpoint and at least 5% savings had to hold together with the fidelity and clock requirements.

| Task | Hits per arm | Late ms per hit | Screen ms per hit | Time saved, 97.5% interval | Half-frequency ms per hit | Delayed by half-frequency |
|---|---:|---:|---:|---:|---:|---:|
| Noisy CIFAR-100 | 16/16 | 687.00 | 653.58 | 4.86% [−8.28, 16.60] | 640.40 | 10/16 hits |
| Tiny ImageNet at 32 × 32 | 15/16 | 910.66 | 851.51 | 6.50% [0.48, 12.07] | 776.73 | 6/15 hits |

The two nominally identical controls differed by −2.85% and −1.81% in total time relative to the twin. Against the first control alone even the Tiny ImageNet interval crosses zero. Allocating the cost of collecting the six calibration paths once to each arm reduces the savings to 2.30% and 3.31%, respectively. Fitting also took 31.9 ms combined. No comparison establishes a general speedup in optimization.

**Where did the seconds go?** On noisy CIFAR-100, the screen saved 0.169 s of validation against the average control, spent an extra 0.107 s in setup, and recorded 0.472 s less update time despite executing the same 2,580 updates. Most of the apparent saving falls outside the intended mechanism. On Tiny ImageNet, the screen saved 1.034 s of validation, spent 0.092 s more in setup and 0.054 s more on the same 2,540 updates. The latter comparison is consistent with an actual reduction in validation cost. These differences are descriptive. In particular the update clock can vary with load, thermal state or interactions between stages.

The initial generation of this experiment uses only a small CNN on one device. The accuracy targets of 486/6,000 and 117/6,000 measure early progress. We cannot infer transfer to mature models, another validation split, or unobserved earlier hits. Across the 12 and 58 observed early rejections, the [additional audit](diagnose.py) found zero at a qualifying control checkpoint and zero lacking a matching control. This includes intermediate rejections. The [frozen audit](results/REPORT.md) separately checks terminal misses and found no discrepancies across 3,046,880 overlapping correctness comparisons.

## Exploratory analysis of the remaining opportunity

**Can another count-only rule do much better?** We considered a fixed rule that may inspect the accumulated correctness count after every batch of 512. It must fully check any claimed hit and can mistakenly reject a passing panel with probability at most 1% for each full count at or above target. It cannot use past checkpoints, image identities or losses. The original development failures define the distribution on which it optimizes expected image savings.

The [proof](OPTIMAL.md) reduces all passing-count constraints to one constraint at the target. It shows that two lower-threshold schedules with one random choice between them suffice, even among rules that see the whole prefix history. [Closely related work](RELATED.md) makes priority uncertain. The [optimizer](optimizer.py) searches the scalar dual numerically. It counts binary strings with exact integers to check the chosen cutoffs, then rounds the more aggressive policy's probability down to a multiple of 2⁻³². Each mixture has risk at most 0.01 at its target. Optimality gaps computed in floating point are numerical checks, not certified bounds. The [small tests](test_optimizer.py) compare against a separate unrestricted prefix-history linear program and enumerate strings to check the risk calculation.

The next table reuses the complete observed late-control counts for evaluation. It is **an exploratory calculation**, separate from the timed study. The candidate was fit on the six development paths per task. For each full count we average over a uniform ordering and the rule's randomization. Gross reductions include any images saved by wrongly skipping the first hit, give no credit for optimizer changes and omit all later recovery costs. The last column relaxes the requirement of a common rule and takes a [separate upper bound](THEORY.md) for each subthreshold count plus at most 60 images per hit. All percentages use the total images checked by the first late control as denominator.

| Task | Full images | One-look expected reduction | Sequential expected reduction | Optimistic ceiling |
|---|---:|---:|---:|---:|
| Noisy CIFAR-100 | 300,000 | 12.34% | 19.29% | 20.71% |
| Tiny ImageNet | 660,000 | 17.92% | 26.77% | 28.40% |

Excluding all credit from missed hits, the sequential rule saves an expected 57,770 and 176,537 images on subthreshold checks. Its expected first-hit misses over the two 16-start rosters are 0.0277 and 0.0387, compared with 0.0192 and 0.0310 for one look. Those are expectations on fixed paths, distinct from the zero observed misses with the deployed rule.

### What an additional decision can cost

Under a **linear price model**, price each validation image at the combined control validation time divided by their combined number of images. Hold everything else fixed. Validation took 21.71% and 40.56% of the control clocks. Multiplying by the image ceilings gives optimistic total savings of **4.50%** and **11.52%**. Even free decisions then leave noisy CIFAR-100 below 5%. These are model-dependent projections. They cannot bound the real clock.

The rule would make 453.0 and 810.5 expected active intermediate decisions, compared with 50 and 110 for one look. Divide the additional expected images avoided by the additional expected decisions, then multiply by price per image. This yields break-even overheads of **0.41 ms** and **0.70 ms per extra decision** compared with one look. The calculation omits the difference in recovery costs, fitting, and batching effects. An implementation should measure those overheads before a new live trial. A smaller number of looks could be faster in practice. If delaying first hits is acceptable, half-frequency monitoring remains the stronger measured cost benchmark.

## Reproduce this supplement

Run the [frozen replay](README.md) first. Then run the following from the repository root with the documented versions. [The saved output](diagnostic.json) includes exact cutoffs and mixing ticks. Floating-point fields may vary by platform.

```sh
PYTHONPATH=late VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B late/diagnose.py > diagnostic-replay.json
```
