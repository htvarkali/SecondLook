# Restarting image classifiers

**0 of 8 settings qualified.** The prespecified criterion for a broad reduction in update cost was not met. Device timing is a separate descriptive check.

Across 32 comparisons, **1** intervals favored TimeRich, **12** favored the comparator and **19** included zero. Unavailable intervals totaled **0**.

## Does the curvature probe reduce work per hit?

Each entry is the percentage change for TimeRich relative to the column method, with a paired interval in brackets. **Negative favors TimeRich.** Work per hit divides total charged updates, including discarded attempts, by the number of hits. A dash means the quantity is undefined or the interval was withheld.

| Setting | Fixed | TimeCheap | TimeControl | MissRich | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 4.53 [2.37, 5.31] | 5.19 [2.50, 7.65] | -1.10 [-4.86, 1.76] | -0.91 [-6.25, 3.82] | No |
| Digits MLP AdamW | 6.17 [6.00, 6.35] | 6.01 [5.30, 6.34] | 0.00 [0.00, 0.00] | -0.61 [-2.74, 1.93] | No |
| Digits CNN SGD | -1.19 [-7.54, 4.77] | 4.45 [-1.63, 10.75] | -5.65 [-11.64, -0.08] | -1.69 [-5.82, 1.71] | No |
| Digits CNN AdamW | 5.45 [5.35, 5.56] | 5.45 [5.35, 5.56] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | No |
| Fashion MLP SGD | 6.44 [6.22, 6.69] | 6.44 [6.22, 6.69] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | No |
| Fashion MLP AdamW | 11.34 [1.90, 24.57] | 4.46 [-5.16, 14.81] | 1.88 [-5.53, 10.61] | 4.18 [-6.71, 16.58] | No |
| Fashion CNN SGD | 5.27 [1.72, 8.02] | 7.10 [5.78, 9.43] | -0.33 [-2.76, 2.01] | -1.02 [-4.32, 1.55] | No |
| Fashion CNN AdamW | 7.04 [4.29, 9.29] | -4.26 [-12.44, 2.24] | 0.10 [-0.46, 0.88] | -0.02 [-0.89, 0.90] | No |

All four upper bounds must be below zero and the estimated saving versus TimeCheap must reach 15%. Decisions use unrounded values. A broad claim requires six or more qualifying settings spanning both datasets, architectures and optimizers. An inconclusive interval does not establish equivalence.

The [primary comparisons](contrasts.csv) use 256 paired CPU starts per setting, forest seed 0 and 20,000 paired bootstrap draws. The 99.84375% percentile intervals target approximately 95% simultaneous coverage across 32 comparisons by Bonferroni adjustment. They condition on fitted policies, panels and targets. Any undefined draw withholds that interval. The shift, alternate forest seeds and device trials are descriptive.

## Update equivalents per hit

Fixed tunes a timeout. Progress thresholds accuracy. Miss rules predict a miss by update 80. Time rules weigh hit probability against capped remaining work at each cutoff. Rich adds two directional curvature probes. TimeControl instead measures gradient variability across other minibatches. Both pay four extra update equivalents on survivors at update 10. The proxy assigns no cost to cheap features or prediction.

| Setting | Fixed | Progress | MissCheap | MissRich | TimeCheap | TimeControl | TimeRich |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 142.59 | 142.44 | 143.24 | 150.42 | 141.69 | 150.71 | 149.04 |
| Digits MLP AdamW | 69.17 | 69.17 | 69.60 | 73.88 | 69.27 | 73.43 | 73.43 |
| Digits CNN SGD | 80.37 | 81.04 | 77.65 | 80.78 | 76.03 | 84.17 | 79.41 |
| Digits CNN AdamW | 99.39 | 99.39 | 99.39 | 104.81 | 99.39 | 104.81 | 104.81 |
| Fashion MLP SGD | 67.64 | 67.64 | 67.64 | 72.00 | 67.64 | 72.00 | 72.00 |
| Fashion MLP AdamW | 144.20 | 147.30 | 147.02 | 154.12 | 153.69 | 157.58 | 160.55 |
| Fashion CNN SGD | 70.96 | 71.71 | 71.08 | 75.47 | 69.75 | 74.95 | 74.70 |
| Fashion CNN AdamW | 69.02 | 68.99 | 88.69 | 73.90 | 77.17 | 73.81 | 73.88 |

Digits and Fashion-MNIST each use a residual MLP and a CNN with momentum SGD or AdamW. A hit is the first monitored accuracy reaching the setting's target on 320 images, checked every five updates from 0 to 80. Compare methods within a row only.

## What the warnings discard

Counts refer to TimeRich on the 256 ordinary starts. Foregone counts warnings on runs that would have hit by update 80. P160 estimates at least one hit within 160 charged updates under independent resampling of attempts. Accuracy averages only accepted hits on 40 withheld Digits or 1,680 withheld Fashion images. It reflects selection on a reused internal panel and cannot establish population accuracy.

| Setting | Hits | Warnings | Foregone | P160 rich | P160 fixed | Accuracy rich | Accuracy fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 137 | 2 | 0 | 64.5% | 78.4% | 93.8% | 93.8% |
| Digits MLP AdamW | 240 | 0 | 0 | 98.4% | 99.6% | 93.9% | 93.9% |
| Digits CNN SGD | 189 | 50 | 27 | 96.1% | 97.6% | 49.8% | 49.3% |
| Digits CNN AdamW | 189 | 0 | 0 | 84.8% | 93.2% | 91.0% | 91.0% |
| Fashion MLP SGD | 235 | 0 | 0 | 98.1% | 99.3% | 76.7% | 76.7% |
| Fashion MLP AdamW | 107 | 43 | 24 | 62.8% | 76.2% | 79.9% | 79.9% |
| Fashion CNN SGD | 220 | 19 | 14 | 98.0% | 99.3% | 70.9% | 70.9% |
| Fashion CNN AdamW | 225 | 18 | 16 | 98.3% | 99.7% | 77.1% | 77.1% |

## Half-scale initialization

Each setting uses 64 fresh starts with initial parameters halved and policies unchanged. Foregone again refers to TimeRich. A zero count leaves cost per hit undefined. After zero hits the exact one-sided 95% upper limit on hit probability is 4.57% on shift and 1.16% on ordinary starts. The [per-policy table](summary.csv) includes all counts, cutoffs, spend and success rates.

| Setting | Fixed hits | TimeRich hits | Foregone | Change vs Fixed (%) | Methods with zero hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 2 | 2 | 0 | 5.00 | None |
| Digits MLP AdamW | 11 | 11 | 0 | 5.02 | MissCheap, MissRich |
| Digits CNN SGD | 0 | 0 | 0 | — | Fixed, Progress, MissCheap, MissRich, TimeCheap, TimeControl, TimeRich |
| Digits CNN AdamW | 4 | 4 | 0 | 5.02 | None |
| Fashion MLP SGD | 53 | 53 | 0 | 5.70 | None |
| Fashion MLP AdamW | 15 | 15 | 0 | 5.04 | None |
| Fashion CNN SGD | 0 | 0 | 0 | — | Fixed, Progress, MissCheap, MissRich, TimeCheap, TimeControl, TimeRich |
| Fashion CNN AdamW | 29 | 24 | 5 | 11.29 | MissCheap |

## Sensitivity to fitting the forest

Entries are changes in TimeRich cost per hit (%) for forest seeds **0 / 1 / 2** on the same evaluation starts. The last column alone uses the shifted starts. These refits assess sensitivity to fitting randomness and add no independent trials.

| Setting | Fixed | TimeCheap | TimeControl | MissRich | Shift vs Fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 4.5 / 4.3 / 5.0 | 5.2 / 3.7 / 3.2 | -1.1 / -0.4 / 0.3 | -0.9 / -0.9 / -0.2 | 5.0 / 5.0 / 5.0 |
| Digits MLP AdamW | 6.2 / 6.2 / 6.2 | 6.0 / 6.2 / 6.2 | 0.0 / 0.0 / 0.0 | -0.6 / 0.0 / 0.0 | 5.0 / 5.0 / 5.0 |
| Digits CNN SGD | -1.2 / -1.3 / 3.3 | 4.5 / 2.4 / 6.9 | -5.6 / -5.4 / 2.0 | -1.7 / -3.2 / 3.5 | — / — / — |
| Digits CNN AdamW | 5.5 / 5.5 / 5.5 | 5.5 / 5.5 / 5.5 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 5.0 / 5.0 / 5.0 |
| Fashion MLP SGD | 6.4 / 6.4 / 6.4 | 6.4 / 6.3 / 6.4 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 5.7 / 5.7 / 5.7 |
| Fashion MLP AdamW | 11.3 / 10.1 / 8.7 | 4.5 / 5.8 / 8.2 | 1.9 / 1.6 / 2.6 | 4.2 / 2.9 / 0.7 | 5.0 / 5.0 / 11.2 |
| Fashion CNN SGD | 5.3 / 5.7 / 4.0 | 7.1 / 7.6 / 6.9 | -0.3 / 1.0 / -2.0 | -1.0 / -0.7 / -1.9 | — / — / — |
| Fashion CNN AdamW | 7.0 / 6.7 / 6.4 | -4.3 / 6.3 / 6.3 | 0.1 / 0.1 / 0.3 | -0.017 / -1.6 / -0.2 | 11.3 / 11.5 / 14.3 |

## Randomized fallback

Each new attempt independently chooses Fixed or TimeRich. Values divide mixture work per hit by Fixed work per hit. A ratio of 1 is parity. The 1.25 bound applies to expected update work under independent restarts and a solvable, positive-cost timeout. It does not bound elapsed time or the cost of any individual run.

| Setting | Ordinary exact | Ordinary MC (SE) | Shift exact | Shift MC (SE) |
| --- | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 1.007 | 1.008 (0.0031) | 1.008 | 1.020 (0.0178) |
| Digits MLP AdamW | 1.010 | 1.011 (0.0011) | 1.008 | 1.013 (0.0070) |
| Digits CNN SGD | 0.998 | 0.996 (0.0016) | — | — |
| Digits CNN AdamW | 1.009 | 1.010 (0.0021) | 1.008 | 1.032 (0.0124) |
| Fashion MLP SGD | 1.011 | 1.011 (0.0013) | 1.009 | 1.008 (0.0017) |
| Fashion MLP AdamW | 1.016 | 1.015 (0.0035) | 1.008 | 1.004 (0.0058) |
| Fashion CNN SGD | 1.008 | 1.005 (0.0013) | — | — |
| Fashion CNN AdamW | 1.011 | 1.011 (0.0011) | 1.016 | 1.022 (0.0037) |

Exact values use the [observed attempt distribution](fallback.csv). Each simulation resamples 100,000 attempts. Parentheses show Monte Carlo standard errors only. They exclude uncertainty from sampling training starts.

## Apple Metal timing

These [synchronized deployments](gpu_summary.csv) time all attempts, including initialization, monitoring, probes, transfers, inference and abandoned work. Data loading, warm-up and policy fitting are excluded. The first numeric column gives TimeRich seconds per hit. Comparison columns give changes in percent.

| Setting | Seconds/hit | Fixed | TimeCheap | TimeControl | MissRich |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 0.1496 | 25.34 [24.44, 26.12] | 5.06 [4.27, 5.74] | 0.56 [0.14, 1.02] | -0.13 [-0.63, 0.40] |
| Digits MLP AdamW | 0.0830 | 23.77 [21.52, 25.88] | 2.15 [-1.47, 5.17] | -0.20 [-1.91, 1.29] | -2.90 [-6.67, 0.08] |
| Digits CNN SGD | 0.0948 | 16.68 [11.78, 23.29] | -6.70 [-17.34, 1.03] | -6.65 [-12.75, -0.37] | -3.69 [-9.08, 0.94] |
| Digits CNN AdamW | 0.1642 | 20.41 [19.24, 21.35] | -14.43 [-30.60, 4.17] | -3.40 [-6.14, -1.07] | -0.48 [-0.99, 0.05] |
| Fashion MLP SGD | 0.0838 | 30.19 [30.09, 30.32] | 8.03 [7.68, 8.29] | 1.81 [1.27, 2.37] | 1.41 [1.04, 1.82] |
| Fashion MLP AdamW | 0.1711 | 41.61 [24.29, 64.61] | 7.23 [-8.44, 24.92] | 0.50 [-16.06, 20.30] | -13.84 [-33.91, 10.79] |
| Fashion CNN SGD | 0.1345 | -5.08 [-29.80, 30.53] | -21.89 [-41.38, 9.85] | -8.18 [-17.48, 1.79] | -8.01 [-17.43, 2.07] |
| Fashion CNN AdamW | 0.1684 | 21.69 [15.01, 30.51] | -27.75 [-48.81, 7.39] | -1.66 [-12.90, 7.90] | -11.86 [-23.60, -0.29] |

| Setting | vs Progress (%) | vs MissCheap (%) | TimeRich hits | Prefix mismatches | Methods with zero hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits MLP SGD | 24.91 [23.39, 26.11] | 5.20 [4.41, 5.99] | 11 | 0 | None |
| Digits MLP AdamW | 24.08 [22.28, 25.91] | 2.72 [-0.44, 5.30] | 21 | 0 | None |
| Digits CNN SGD | 17.10 [11.85, 24.17] | -4.46 [-11.01, 1.03] | 19 | 0 | None |
| Digits CNN AdamW | 17.38 [14.78, 19.98] | 4.27 [3.52, 4.90] | 14 | 0 | None |
| Fashion MLP SGD | 29.49 [27.72, 30.91] | 7.01 [5.21, 8.58] | 19 | 0 | None |
| Fashion MLP AdamW | 28.45 [6.60, 53.45] | -5.10 [-13.87, 6.62] | 10 | 0 | None |
| Fashion CNN SGD | -15.73 [-39.74, 25.90] | -0.62 [-6.64, 5.95] | 19 | 0 | None |
| Fashion CNN AdamW | 13.08 [7.64, 19.20] | -26.19 [-36.11, -16.95] | 19 | 0 | None |

Each setting has 21 fresh starts on one M1 GPU. A prefix mismatch means policies differed in accuracy on a shared monitored prefix. Inspect mismatches before assuming identical trajectories. The [descriptive limits](gpu_contrasts.csv) use the 2.5th and 97.5th percentiles of all 27 ordered paired resamples of three randomized order blocks. Three blocks on one device cannot establish a general speed advantage.
