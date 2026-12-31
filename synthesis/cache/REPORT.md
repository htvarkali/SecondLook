# Cached rankings saved validation work but missed both timing targets

**Margin took 4.96% longer than optimized Uniform on Fashion-MNIST and 2.19% longer on KMNIST.** It scored 12.15% and 13.43% fewer validation images, respectively. Against Full, Margin saved 10.05% of elapsed time on KMNIST. On Fashion it took 1.50% longer, with an interval spanning zero. Margin returned every first passing checkpoint on both tasks.

The [protocol](PROTOCOL.md) required at least 96 Full successes per task, agreement on overlapping predictions and first hits for all six screens, and at least 3% savings with positive lower interval endpoints against both Full and Uniform on each task. **Neither task passed.** KMNIST also failed the first-hit requirement for Uniform and Union. The stronger test against all seven alternatives failed as well. No two selected policies coincided.

## What we timed

Each task used 16 paired campaigns of eight starts per arm, with identical initialization and batch streams across arms. All 2,048 timed attempts eventually passed. Each task used 35,424 training examples, a 12,288-example development panel and one disjoint 12,288-example evaluation panel drawn from the training archive. Official test data were untouched. Fashion reuses a data source from the [earlier trial](../priority/REPORT.md) with a new split.

| Task | Required correct | First check | Late start | Development time |
|---|---:|---:|---:|---:|
| Fashion-MNIST | 9,903 | 88 | 112 | 16.80 s |
| KMNIST | 10,373 | 92 | 120 | 14.61 s |

The small ReLU networks trained with AdamW and checked every four updates through 176. Full scored the entire panel at each check. Late began full checks at the development-optimized update. Uniform used a multistage random sample. For the remaining arms the first two starts ran Uniform and supplied predictions at their verified hits. Both succeeded in every campaign. Their entire cost counts. The next six starts shared a fresh order and a policy that used the two anchors.

Votes ranks by anchor error count. Union takes every item either anchor missed. [Bet](BET.md) uses the mean error indicator to bet on residuals in random order. Single and Margin rank by the sum of within-anchor logit margin ranks. Single uses one look. Margin selected three looks on both tasks, prioritizing 4,096 items on Fashion and 3,072 on KMNIST. All successes require full verification.

## Savings relative to each comparator

Time savings equal 100 × (1 − Margin cost per verified hit / comparator cost per verified hit). Positive numbers favor Margin. The main comparison counts delayed hits and charges all work through success. The two blocks each contain eight campaigns in balanced randomized arm order. Forecast error is observed minus frozen savings in percentage points. Images count validation examples scored, including repeated evaluations.

| Task | Comparator | Time % | 97.5% CI | Block 1 % | Block 2 % | Forecast % | Error pp | Images % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion | Full | −1.50 | [−6.25, 5.47] | 0.34 | −3.32 | −1.90 | 0.41 | 38.82 |
| Fashion | Late | −12.92 | [−23.61, 4.95] | −5.22 | −21.40 | −24.98 | 12.06 | −48.90 |
| Fashion | Uniform | −4.96 | [−6.04, −3.89] | −5.16 | −4.77 | −4.50 | −0.46 | 12.15 |
| Fashion | Votes | −0.68 | [−2.27, 0.64] | −2.07 | 0.61 | 0.84 | −1.52 | 2.83 |
| Fashion | Union | 0.92 | [−0.61, 2.42] | 0.85 | 0.99 | 0.61 | 0.31 | 1.77 |
| Fashion | Bet | 4.25 | [2.22, 6.36] | 4.23 | 4.28 | −2.97 | 7.23 | 9.73 |
| Fashion | Single | −3.75 | [−5.02, −2.52] | −4.01 | −3.50 | −2.24 | −1.51 | 2.98 |
| KMNIST | Full | 10.05 | [7.81, 12.05] | 9.71 | 10.38 | 9.86 | 0.20 | 46.61 |
| KMNIST | Late | −32.00 | [−42.47, −24.97] | −33.47 | −30.61 | −15.99 | −16.01 | −101.07 |
| KMNIST | Uniform | −2.19 | [−7.98, 1.20] | −5.84 | 1.13 | 0.02 | −2.21 | 13.43 |
| KMNIST | Votes | 0.13 | [−3.98, 2.75] | −0.38 | 0.63 | 1.49 | −1.36 | 7.19 |
| KMNIST | Union | −1.59 | [−5.85, 1.20] | −4.11 | 0.75 | 1.34 | −2.93 | 3.69 |
| KMNIST | Bet | 11.86 | [7.33, 18.63] | 15.17 | 8.38 | 0.19 | 11.67 | 14.34 |
| KMNIST | Single | −3.37 | [−10.69, 1.22] | −7.07 | −0.01 | −0.15 | −3.22 | 5.47 |

Each interval uses 20,000 paired percentile bootstrap draws of entire campaigns within a task. All ratios were defined. The KMNIST estimate against Uniform changed sign between blocks. The only comparator against which Margin cleared the numerical timing thresholds on both tasks was Bet.

## First-hit audit

All arms had 128 verified hits per task, zero lost hits, zero invalid hits and zero discrepancies in overlapping correctness bits. Margin made no wrong rejections. The table lists every deviation from the first common-grid hit. A wrong rejection discards a passing check. Multiple such checks can belong to one start. Late skips checks by design. Under the strict endpoint all elapsed time counts and only on-time hits enter the denominator. All unlisted contrasts and intervals remain unchanged.

| Task | Arm | Wrong rejections | Delayed starts | Total extra updates | On time | ms per on-time hit | Margin saving % | 97.5% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion | Late | 0 | 101 | 1,684 | 27 | 318.39 | 76.18 | [66.71, 84.07] |
| KMNIST | Late | 0 | 62 | 652 | 66 | 164.86 | 31.94 | [17.69, 46.15] |
| KMNIST | Uniform | 2 | 1 | 12 | 127 | 110.67 | −1.39 | [−7.09, 2.02] |
| KMNIST | Union | 1 | 1 | 4 | 127 | 111.33 | −0.79 | [−5.39, 2.54] |

Late had the lowest observed time per eventual hit on both tasks. Its strict cost reflects the scarcity of on-time hits. A user who can accept a later checkpoint faces a different choice. The 1% risk bound applies to a fixed start's first passing check under the [protocol assumptions](PROTOCOL.md#risk-and-audit). It gives no joint guarantee across eight starts sharing an order.

## What consumed the time

All time columns are milliseconds. Forecast and observed totals are per verified hit. Components are means per start and sum to observed time up to rounding because all attempts passed. Setup covers model, optimizer and batch preparation. Pack covers the first permutation, boundary construction and panel packing. Extract and Sort cover anchor scores and rule preparation, including the predictor for Bet. Repack includes the fresh order, new tables where needed and panel rearrangement. Validation includes runtime decisions. Full's post-hit audit work is excluded.

| Task | Arm | Forecast | Observed | Images/hit | Setup | Train | Validate | Pack | Extract | Sort | Repack |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion | Full | 74.01 | 74.72 | 56,544 | 0.99 | 48.93 | 24.80 | 0.000 | 0.000 | 0.000 | 0.000 |
| Fashion | Late | 60.34 | 67.16 | 23,232 | 1.65 | 55.21 | 10.29 | 0.000 | 0.000 | 0.000 | 0.000 |
| Fashion | Uniform | 72.17 | 72.25 | 39,376 | 0.97 | 46.90 | 18.97 | 5.417 | 0.000 | 0.000 | 0.000 |
| Fashion | Votes | 76.05 | 75.32 | 35,600 | 0.97 | 46.62 | 17.00 | 5.447 | 0.008 | 0.141 | 5.142 |
| Fashion | Union | 75.88 | 76.54 | 35,216 | 0.97 | 47.62 | 17.16 | 5.461 | 0.008 | 0.136 | 5.183 |
| Fashion | Bet | 73.24 | 79.21 | 38,320 | 0.97 | 47.54 | 24.25 | 5.434 | 0.008 | 0.015 | 0.996 |
| Fashion | Single | 73.77 | 73.10 | 35,656 | 0.97 | 47.06 | 16.83 | 5.458 | 0.093 | 0.392 | 2.298 |
| Fashion | Margin | 75.42 | 75.84 | 34,592 | 0.97 | 47.36 | 16.58 | 5.501 | 0.084 | 0.392 | 4.943 |
| KMNIST | Full | 106.68 | 124.75 | 95,808 | 1.12 | 70.13 | 53.50 | 0.000 | 0.000 | 0.000 | 0.000 |
| KMNIST | Late | 82.91 | 85.01 | 25,440 | 1.09 | 69.79 | 14.13 | 0.000 | 0.000 | 0.000 | 0.000 |
| KMNIST | Uniform | 96.19 | 109.80 | 59,088 | 1.09 | 69.27 | 35.34 | 4.103 | 0.000 | 0.000 | 0.000 |
| KMNIST | Votes | 97.63 | 112.36 | 55,112 | 1.09 | 69.80 | 33.27 | 4.159 | 0.008 | 0.134 | 3.902 |
| KMNIST | Union | 97.47 | 110.46 | 53,112 | 1.08 | 69.32 | 31.79 | 4.117 | 0.008 | 0.137 | 3.996 |
| KMNIST | Bet | 96.35 | 127.31 | 59,712 | 1.11 | 74.50 | 46.58 | 4.126 | 0.008 | 0.007 | 0.988 |
| KMNIST | Single | 96.03 | 108.55 | 54,112 | 1.09 | 69.15 | 31.82 | 4.098 | 0.083 | 0.388 | 1.925 |
| KMNIST | Margin | 96.17 | 112.21 | 51,152 | 1.11 | 70.90 | 31.38 | 4.376 | 0.086 | 0.397 | 3.954 |

Relative to Uniform, Margin saved 2.39 ms and 3.96 ms of validation per start on Fashion and KMNIST. Extra preparation cost 5.50 ms and 4.71 ms, respectively, mostly for the second permutation, tables and packing. Setup and training together took an additional 0.47 ms and 1.65 ms. These are measured differences on a shared machine. The clocks cannot isolate their causes.

The [frozen forecasts](development/freeze.json) used 14 development starts per task, two as anchors and 12 for fitting. Offline development costs above are separate. Prices below are mean milliseconds per chunk over 12 post-warm-up repetitions. Column headings give chunk size in units of 1,024 images.

| Task | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion | 0.385 | 0.740 | 1.118 | 1.413 | 1.849 | 2.155 | 2.576 | 2.838 | 3.308 | 3.628 | 3.902 | 4.222 |
| KMNIST | 0.553 | 1.045 | 1.463 | 1.965 | 2.618 | 3.086 | 3.777 | 4.197 | 4.935 | 5.582 | 6.050 | 6.594 |

Forecasts charged for packing and preparation but omitted anchor score extraction and numerical betting updates. Both were timed in evaluation. The forecast approximated a mistaken rejection by charging for the full suffix. It did not predict all changes in check frequency, training time or chunk costs. For example, Bet's actual KMNIST chunks at development prices cost 28.43 ms per start, while measured validation took 46.58 ms. That gap includes any price drift and decision overhead.

## Receipts and scope

The design was recorded at `120bc0e57f55b6be5c8448a4f2e2f7585e0c3716` and the freeze at `19cee16f609645a2067f46ddea4ff6fe12df4e5d`. The [evaluation session](results/session.json) references the [freeze](development/freeze.json) by SHA-256. The [completion manifest](results/complete.json) covers that session and 256 campaign logs. The recorded freeze closed at 07:54:23 UTC on 2026-12-31. Evaluation ran from 07:57:55 to 08:04:15 UTC.

From this directory, `python audit.py --verify` checks the receipts, reconstructs the selected policies' development scores, replays decisions and produces the [summary](summary.json) without training. The audit checks saved margin signs and reconstructs ranks from the logged values. Recomputing exact margins from raw logits is outside the archive.

The intervals describe these fixed policies and panels on one shared M1 CPU running single-thread FP32 PyTorch. The bootstrap resamples campaigns, with only 16 per task. Shared load could correlate campaigns. The two blocks do not supply independent hardware replication. The study does not establish a speedup on GPUs, other panels or less frequent validation schedules.
