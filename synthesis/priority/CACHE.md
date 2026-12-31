# Reusing historical rankings on CNNs

This post hoc test measures price tolerance on **existing** trajectories. The [source](cache_transfer.py) and [results](cache_transfer.json) show all four network and task combinations for two group sizes and two cache sizes. These starts appeared in prior timing studies. Nothing was trained again. An earlier exploration used pooled residual starts to study group scoring. Treat this as a stress test, even though the code separates training starts used for ranking from those used for scoring.

## Inputs and scope

The [earlier full checks](../../readcost/results/session.json) supply the final complete predictions of each start regardless of success. For each network and dataset, take the four largest earlier seed numbers, or all 24 plain and eight residual starts per task. A score is the number of those models correct at their respective final checks. Break ties in ascending order of fixed random keys from a PCG64 permutation seeded 115001. The low accuracy targets make correct predictions the minority. Inspect likely correct items first, the reverse of the choice for MNIST and Fashion-MNIST.

Score on the later full arms of the [plain experiment](../../plaincheck/results/session.json) and [residual replication](../../replicate/results/session.json), with 36 starts per task and architecture. Verify the original file hashes, ordered [split identifiers](../../late/calibration/session.json), disjoint start seeds, all 6,000-bit counts and first-hit grids. The [shared full-arm runner](../../readcost/read_live.py) uses the original panel order. A bit of one means correct in these older logs. Ordered examples and labels are reused across starts. The grids begin at updates 140 and 100 for noisy CIFAR-100 and Tiny ImageNet respectively, every ten updates through first hit or 240. We used all scheduled observations, including hits.

## Two rules and two controls

Apply the two existing group and prefix fractions, with no new search. Rule A inspects 750 specified items as part of a 2,500-item prefix. Rule B inspects 1,500 as part of 3,000. Use the exact deterministic hypergeometric boundary at 1% on a uniform complement. The [upper bound](PRICES.md) on adaptive uniform policies uses 100 bins of width 60. Subtracting the correct predictions in a group with no change to the required total elsewhere would be invalid. The implementation subtracts observed errors from the allowed error count and tests only the remaining population.

For a competitor on the full historical order we also report the [free-read optimum](FIXED_ORDER.md) in both forward and reversed order, including reversal of ties. Both can access the entire ranking. With so few correct answers, deterministic certification generally requires almost the entire panel. These two controls do not exhaust all uses of ranking information.

## Results

Prices below are in units of a full panel. The uniform upper bounds round up and ranked lower bounds round down. The final column uses all cached scores. It bounds the higher of the two fixed-order free-read optima from above.

| Stream | Failed / total | Uniform upper | Four A | Four B | All A | All B | Fixed upper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain, noisy CIFAR-100 | 61 / 97 | 0.18513 | 0.15987 | 0.16784 | 0.17687 | 0.20132 | 0.01933 |
| Plain, Tiny ImageNet | 176 / 212 | 0.22170 | 0.18943 | 0.17362 | 0.22554 | 0.21686 | 0.01369 |
| Residual, noisy CIFAR-100 | 235 / 267 | 0.39004 | 0.37163 | 0.34496 | 0.37991 | 0.35950 | 0.03345 |
| Residual, Tiny ImageNet | 469 / 486 | 0.39964 | 0.38607 | 0.34313 | 0.41004 | 0.36116 | 0.01769 |

With four cached starts there is no certified separation against adaptive uniform screening. With the full cache, A clears the uniform upper bound on the two Tiny ImageNet distributions and B on plain noisy CIFAR-100. Neither clears it on residual noisy CIFAR-100. Overlap alone does not establish that a uniform policy wins. For example the best single uniform lower bound on residual noisy CIFAR-100 is 0.35172 on the 60-item grid, so 0.37991 lies between that lower bound and the adaptive ceiling. Do not use the better column in each row as a deployable rule.

This analysis assigns no price to obtaining or storing the cache, packing examples or synchronizing execution. The estimates depend on the empirical frequency of early failures. More samples, a later target or different panel identities can change the ranking. The measured timing claims remain confined to the [five frozen arms](REPORT.md).
