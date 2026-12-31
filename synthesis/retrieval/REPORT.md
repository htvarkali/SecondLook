# How much time can exact ranking shortcuts save on MovieLens?

[Design](PROTOCOL.md) · [Frozen policies](pilot.json) · [Timing records](results.jsonl) · [Analysis](analysis_rank.py)

**Flex saved 21.74% against a full matrix scan. The simple doubling schedule was faster on average.** Double took 118.80 ms per success and Flex took 122.33 ms. Both recovered all 28 first crossings. Only one of nine primary comparisons met the win criteria. The prespecified tests failed to establish an advantage over the full set of controls under either stopping objective.

The reason to examine the baseline closely is that Double spent only **2.957%** of its measured time on ranking calls. Holding all other times and stopping points fixed, even free scoring would fall short of the 3% threshold. This calculation concerns one measured workload. Changes to setup, training or checkpoint selection can also change total time.

## What was locked

The [design commit](https://github.com/htvarkali/SecondLook/commit/8538755720f6cf359a56f7c8c1562d87518db791) preceded development. The [policy commit](https://github.com/htvarkali/SecondLook/commit/f599f53307176041e47d9bbb7ac18ef164944f6b) preceded evaluation. We trained 32-dimensional BPR factors on 569,331 positive pairs from MovieLens 1M. Each check followed 284,665 updates, up to 16 checks. Validation ranked held-out movies against a catalog of 3,706 movies, excluding training positives. Ten eligible movies ahead of the target certify a user miss. A checkpoint passes once 189 of 3,967 users are certified top-ten hits and fails once 3,779 misses are certified. Exactness refers to these decisions on the specified quantized model.

Two rate-selection starts chose 0.06. Eight other development starts set the threshold to 94 of 1,983 users, transferred with upward rounding. Single used a cut at 128. Inner and Nested both chose cuts at 32, 128 and 512 before the final catalog depth. Inner drops individual misses. Nested can also reject the entire checkpoint. Priority additionally orders the surviving users before the last stage. Double starts at 64 and doubles through 2,048 before finishing. Raw methods retain catalog order. The other screened methods use decreasing training popularity.

Flex selected Nested at checks 1–2 and 8, Priority at 3–4 and 7, Double at 5–6, and Row at 9–16. Of its 256 calls, 79 used Nested, 81 Priority, 55 Double and 41 Row. Reusing control actions makes the comparison a test of the whole selected policy.

The pilot searched 16 suffixes and 65,535 nonempty masks while preserving its eight successes. Both Late policies chose checks 6–16 and both Subset policies chose 6–10. Late and Subset used Double. FlexLate and FlexSubset used the same checkpoint-specific actions as Flex at the retained checks.

## Decision audit

Each of 28 seeds ran all 14 arms on the same training stream, in two randomized Williams squares. All 392 attempts were retained. The separate full-trajectory reference agreed on **3,002 of 3,002** visited decisions, comprising 2,624 rejections and 378 passes. All 940 returned exact counts agreed. The reference shares native scoring code, so this audit cannot exclude a shared defect.

| Arms | Successes per arm | First | Delayed | Failed | Checks | Training intervals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Each of the ten arms from Full through Flex | 28 | 28 | 0 | 0 | 256 | 256 |
| Late, FlexLate | 28 | 27 | 1 | 0 | 118 | 258 |
| Subset, FlexSubset | 21 | 20 | 1 | 7 | 103 | 285 |

Seed 63123 crossed at check 5 with 192 hits, fell to 178 at check 6 and reached 196 at check 7. All four relaxed schedules delayed this success by two checks. Seven other seeds first crossed at checks 11–14, beyond the Subset window. Both Subset policies trained those seven starts to the horizon without recording a success. No candidate lost a success relative to its matched primary comparator, because the two policies in each relaxed comparison missed the same starts.

## Measured costs

Each time column is in milliseconds per success. Failed attempts remain in the numerator. Setup includes model construction, mask packing and any popularity ordering. Score includes ranking calls, conversions and any user prioritization. Total includes Python overhead, so the components need not sum exactly. With stream additionally charges the full pre-generated training stream per attempt. Pairs counts millions of catalog score positions across all starts, including positions masked after scoring. Separate target scores are timed but excluded from this count.

| Arm | Setup | Train | Score | Total | With stream | Pairs (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 3.58 | 114.93 | 37.72 | 156.32 | 391.35 | 3763.64 |
| RawRow | 3.60 | 108.25 | 8.87 | 120.80 | 355.83 | 375.61 |
| RawDouble | 3.50 | 111.31 | 9.01 | 123.89 | 358.92 | 463.69 |
| Row | 4.24 | 111.15 | 5.04 | 120.50 | 355.53 | 179.56 |
| Double | 4.26 | 110.96 | 3.51 | 118.80 | 353.83 | 96.91 |
| Single | 4.15 | 111.43 | 5.62 | 121.29 | 356.32 | 261.09 |
| Inner | 4.26 | 115.05 | 6.07 | 125.46 | 360.49 | 205.10 |
| Nested | 4.11 | 112.45 | 3.64 | 120.27 | 355.30 | 83.62 |
| Priority | 4.21 | 111.19 | 3.59 | 119.07 | 354.10 | 82.21 |
| Flex | 4.15 | 114.48 | 3.64 | 122.33 | 357.36 | 92.32 |
| Late | 5.65 | 112.39 | 2.08 | 120.17 | 355.20 | 59.17 |
| FlexLate | 4.54 | 115.67 | 2.45 | 122.74 | 357.77 | 62.22 |
| Subset | 5.57 | 164.35 | 2.29 | 172.30 | 485.68 | 48.27 |
| FlexSubset | 5.78 | 165.99 | 2.45 | 174.32 | 487.69 | 49.84 |

The deployment clock excludes loading, compilation, warm-up, disposal, reference passes, logging, stream generation and pilot selection. Stream generation averaged 235.03 ms per attempt. The common learning-rate search took 2.607 s and the policy pilot took 10.347 s. In the conservative sensitivity below, each candidate separately pays the full policy pilot once across the 28 starts while its controls receive free selection. Neither side pays the common rate search.

| Candidate | Deployment | With pilot | With stream and pilot |
| --- | ---: | ---: | ---: |
| Flex | 122.33 | 491.88 | 726.91 |
| FlexLate | 122.74 | 492.28 | 727.31 |
| FlexSubset | 174.32 | 667.05 | 980.42 |

Even the Full comparison reverses with that pilot charge. At the observed deployment difference of 33.99 ms per success, matching the one-time policy cost against Full would require 305 successes if that difference persisted. There is no positive observed deployment saving against Double to amortize.

## Primary comparisons

Savings are 100 times one minus the first arm's time per success divided by the second's. Negative values favor the second. The interval endpoints use 50,000 paired resamples of whole seeds, PCG64 seed 66117, at 99.5% per comparison. All resampled ratios were defined. The nine primary intervals have a nominal Bonferroni family error budget of 4.5%. A win requires at least 3% deployment savings, a positive lower endpoint, no lost paired successes and at least 21 Full successes. A family claim requires all its comparisons. Score and With stream are descriptive percentage savings on their respective clocks.

| Comparison | Saving (%) | Lower | Upper | Score (%) | With stream (%) | Win |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Flex vs Full | 21.74 | 13.28 | 29.86 | 90.36 | 8.68 | Yes |
| Flex vs RawRow | -1.27 | -11.21 | 4.12 | 59.00 | -0.43 | No |
| Flex vs RawDouble | 1.26 | -7.33 | 6.09 | 59.64 | 0.44 | No |
| Flex vs Row | -1.52 | -12.99 | 4.64 | 27.81 | -0.52 | No |
| Flex vs Double | -2.97 | -10.92 | 1.85 | -3.54 | -1.00 | No |
| Flex vs Single | -0.86 | -11.30 | 5.62 | 35.30 | -0.29 | No |
| Flex vs Inner | 2.49 | -10.25 | 14.39 | 40.07 | 0.87 | No |
| FlexLate vs Late | -2.13 | -12.84 | 10.03 | -18.00 | -0.72 | No |
| FlexSubset vs Subset | -1.17 | -5.20 | 3.37 | -7.01 | -0.41 | No |

Double was the fastest observed first-crossing control. Late was the faster of the two relaxed controls. These are descriptive minima. Flex evaluated 4.74% fewer catalog positions than Double but spent 0.125 ms more per success in scoring. Of the 3.532 ms total difference, 3.522 ms came from training time despite identical update counts. Flex savings against Double were -6.34% and +0.75% in the two squares. Neither that variation nor the pooled interval supports a reliable training penalty.

## Exploratory comparisons

These use the same resamples and interval widths. They have no confirmatory win designation.

| Comparison | Saving (%) | Lower | Upper | Score (%) | With stream (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nested vs Inner | 4.13 | -2.13 | 10.73 | 39.95 | 1.44 |
| Priority vs Nested | 1.00 | -3.15 | 6.82 | 1.51 | 0.34 |
| Double vs RawDouble | 4.11 | 1.38 | 6.84 | 61.02 | 1.42 |
| Row vs RawRow | 0.25 | -2.54 | 2.77 | 43.20 | 0.08 |
| Flex vs Late | -1.80 | -14.19 | 10.48 | -74.96 | -0.61 |
| Flex vs Subset | 29.00 | 4.15 | 54.90 | -58.72 | 26.42 |

At identical depth cuts, whole-checkpoint rejection removed 59.23% of the catalog positions scored by Inner and saved 39.95% of scoring time. The total-time interval for Nested against Inner spans zero. Ordering by training popularity helped Double more than Row in this run. The Flex versus Subset advantage reflects seven lost Subset successes. Flex was faster on only six of their 21 jointly successful starts.

## How much opportunity remains?

Double spent 3.513 ms of 118.801 ms per success on scoring. Saving 3% requires 3.564 ms. With other costs fixed, eliminating every score call would leave 115.287 ms, missing the target by 0.051 ms. This arithmetic ceiling is exact for the recorded decomposition. It is sensitive to timing noise and excludes any additional reduction in setup. With stream generation charged, scoring accounts for 0.993% of Double's time.

A separate calculation asks what **changing the inspection order after feedback** can buy in a hypothetical failing panel with a known replacement cap. For 3,779 old misses and 188 other users, [ceiling.py](ceiling.py) gives a [fixed-grid batch](SHARP.md) minimax saving supremum of 1.1220% over caps and tariffs, peaking at 179 replacements. The [two-price individual](FIXED.md) bound is at most 0.001385% across caps. For fixed cap and growing groups these upper bounds shrink respectively as the reciprocal of the product of group sizes and the inverse square of the old group size. These limits compare optimal fixed and adaptive orders with only old membership available. MovieLens uses graded ranking information and changes the work within each query. The timing study neither assumes that turnover promise nor tests either limit.

The evidence covers one single-threaded Apple silicon CPU, one split, one selected rate, quantized scoring and a pilot-derived operational target. Development and evaluation users have disjoint holdouts but share a training corpus. Transfer to future calendar periods or other hardware remains untested. The intervals describe matched starts in this timing session. They omit uncertainty from tuning, user-panel selection and serial drift.

## Reproduce the analysis

From this directory, the commands below read the recorded aggregate evidence without training or downloading ratings. The [protocol](PROTOCOL.md) gives separate commands for a fresh run and the MovieLens attribution and use conditions.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis_rank.py
python ceiling.py
~~~
