# Adaptive validation against all 2,048 masks

**Adaptive reads beat every original fixed mask on both tasks. The agreed test still failed.** A separately tuned two-look control beat adaptive reads by 443.47 image equivalents on noisy CIFAR-100. The newer joint rule beats that control on both sets of reused paths in a separate exploratory calculation. Measured time is a different outcome.

[Approved comparison and sensitivity](../frontiers/results/probe-5/NOTE.md) · [All scores](../frontiers/results/probe-5/probe.csv) · [Mask CSV](post/roster.csv) · [Protocol](../syncstudy/ADAPTIVE.md) · [Next timing test](PROTOCOL.md)

## What was compared

Keep all checkpoints from the late start through first success or horizon for the 36 training runs with optimized full checks per task. This gives 110 noisy CIFAR-100 and 220 downsampled Tiny ImageNet validation checks. Average over uniform orders of the 6,000 validation images conditional on each observed count. This calculation omits elapsed training and validation time.

A larger number means a better net saving relative to full late validation. Each entry totals **failure images omitted − 250 × extra reads − 6,000 × missed passing checks** across the 36 starts. Scores can be fractional. A successful check receives no credit for skipped images. All choices were fitted on six earlier development paths per task except where the row explicitly says hindsight. Outcome data and earlier studies were already public. Keep these comparisons exploratory.

| Policy | Noisy CIFAR-100 | Tiny ImageNet | Status |
|---|---:|---:|---|
| Optimized full late | 0 | 0 | Reference |
| One look | 64,085.51 | 219,743.07 | Original control |
| Two looks with conditional second check | **73,719.79** | 245,944.22 | Original control |
| Development-selected fixed mask | 49,583.44 | 195,848.50 | Original control |
| Adaptive lengths within the same thresholds | 73,276.32 | **253,627.49** | Original candidate |
| Best original fixed mask in hindsight | 49,583.44 | 201,382.49 | Post hoc |
| Fixed order with flexible stopping | 66,896.46 | 232,515.16 | Post hoc |
| Flexible stopping, order selected in hindsight | 67,200.67 | 232,515.16 | Post hoc |
| Jointly selected lengths and rejection regions | 82,619.55 | 275,559.21 | New exploratory policy |

![Conditional scores of all shared masks compared with the best separate masks and adaptive reads](masks.png)

### Why the two-look result matters

The original fixed grid inherits rejection cutoffs and a two-component mixture from a previous calibration. A bit in the mask selects a prefix length of 512, 1,024, …, 5,632, with the least significant bit first. Reject when eligible and skip later reads when rejection becomes impossible. Mask zero finishes directly. The one- and two-look controls use their own thresholds. The latter can decline further reads on promising prefixes. Beating all the masks need not beat this policy.

The [audit](post/summary.json) covers 2,048 labels × two components × two datasets, 8,192 CSV rows. On Tiny, bit zero originally selects a disabled cutoff. There are only 1,024 distinct enabled subsets in each component there. On CIFAR there are 2,048. The development masks were 288 in both components on CIFAR and 208 on Tiny. The best hindsight choices were 288 and 656, respectively. Allowing different masks in the two components gives 4,194,304 labeled pairs per task, with duplicates. Every pair lost to adaptive reads at these weights and prices. [roster.py](roster.py) checks forward propagation against the existing backward method with tolerance 0.000001. These floating-point comparisons reuse input extraction and fitting.

[The harder control](post/flexible.json) can finish directly at any point, decline an eligible rejection or use a disabled stage for information. The next selected length is fixed if it continues. Both tasks selected mask 2000 on development. Even if we choose the best order on the evaluation paths among all such development-fitted policies, adaptive reads retain 6,075.65 and 21,112.33 image equivalents, respectively. This hindsight search does not reoptimize stopping on evaluation. The [commitment theorem](SEPARATION.md) makes a stronger statement on the development distributions only.

The primary adaptive rule saves an additional 9,666.92 failure images on CIFAR compared with the two-look rule but needs 41.23 extra reads beyond that control. At 250 per read this consumes the gain even after crediting fewer expected misses. At a fee of 125 the separately refitted adaptive comparison wins both tasks, while at 500 it loses both. Those secondary prices cannot change the original decision.

## Independent question after the comparison

[Joint optimization](README.md) changes both the rejection decisions and the jump lengths. Its implementation and fitted policy preceded the original probe's evaluation. This extra analysis was outside the approved comparison. The [conditional transfer calculation](post/transfer.json) applies the frozen tables without tuning to the same 36 paths per task.

| Joint policy | Failure images saved | Extra reads | Expected missed hits | Break-even fee vs full |
|---|---:|---:|---:|---:|
| Noisy CIFAR-100 | 117,479.86 | 137.40 | 0.0850 | 851.30 |
| Tiny ImageNet | 335,175.97 | 236.37 | 0.0875 | 1,415.81 |

Holding the policy and miss price fixed, the break-even fee equals (saved − 6,000 × expected misses) / extra reads. A GPU wait has no universal exchange rate in images. On Tiny the joint rule saves slightly fewer failure images than the earlier adaptive rule, yet uses about 88 fewer extra reads. Neither the recovery trajectory after a miss nor reordering and batch-size costs are represented.

Use 20,000 paired bootstrap resamples of **whole starts** with PCG64 seeds 51270 and 51271 to summarize path variation. The percentile ranges below are descriptive 95% intervals on the conditional mean advantage per start, ignoring variation from development, order draws, post hoc selection and new datasets.

| Contrast | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|
| Adaptive vs fixed | +658.1 [+538.0, +778.2] | +1,605.0 [+1,288.5, +1,949.1] |
| Adaptive vs two looks | -12.3 [-60.5, +34.7] | +213.4 [+57.8, +392.9] |
| Joint vs adaptive | +259.5 [+197.7, +320.2] | +609.2 [+427.5, +797.3] |
| Joint vs two looks | +247.2 [+165.6, +330.1] | +822.6 [+611.6, +1,061.7] |

The [live design](PROTOCOL.md) therefore compares four rules on fresh seeds with measured wall time per verified hit. Its primary result requires simultaneous practical improvement on both tasks and unchanged stopping outcomes. The earlier [GPU evidence](../syncstudy/FINDINGS.md) remains a failed joint test. See [reproduction instructions](README.md).
