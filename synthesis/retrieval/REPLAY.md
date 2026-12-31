# When does deferring an exact ranking check save time?

[Protocol](ONLINE.md) · [Frozen pilot](anchor.json) · [Aggregate timings](replay.jsonl) · [Analysis](analysis_online.py)

**Wait saved 11.08% against refreshing every changed user at every eight-event check. It saved only 2.07% against Jump, which already skips checks that cannot pass.** Four of 15 primary comparisons met the prespecified win criteria. No cadence cleared all four first-crossing controls. None of the three delayed comparisons passed.

Lazy, the simpler rule that refreshes the oldest pending users only until the decision is certain, had the lowest observed first-crossing time at 8 and 64 events. Wait had the lowest at 512 events, where it skipped no checks and performed exactly the same ranking work as Lazy. These minima do not establish a fastest method.

## What the clock measures

The [design commit](https://github.com/htvarkali/SecondLook/commit/485dd7c51468f37ffe5fd3ee471ceb4d48c1d187) preceded pilot fitting. The [anchor commit](https://github.com/htvarkali/SecondLook/commit/a61b5feeaaaa0f3781a6e5e277356cd86d7a58c1) preceded evaluation. The [joint-training study](REPORT.md) changes both user and movie factors. Here we fit the movie catalog on 287,642 historical positives, freeze it and update only one user's vector and exclusions per event. An unchanged user's previous ranking decision stays valid. This allows exact reuse between checks.

The 1,552 evaluation users had no positive rating up to the cutoff. Each contributed 20 adaptation events and one later positive as a fixed query. We replayed up to 31,040 events against 3,706 movies. The target was 158 users whose query ranked in their top ten on the quantized model. Eight pilot starts on 776 other users gave a final median of 99 hits. Taking 80% and rounding down gave 79, then transferring the fraction gave 158. All eight pilot starts crossed at each cadence. The pilot cost 1.274 s in total.

Every cadence used the same 28 evaluation seeds. All 14 methods in a seed shared its fitted catalog and event stream. The two randomized Williams squares balanced execution positions and neighboring methods within each cadence. All **1,176 timed attempts** remained in the analysis.

Census scored every row. Rescan could stop at the checkpoint decision. Dirty refreshed all changed users. Lazy used the oldest pending user first and Stack used the newest. EagerWitness, Witness and Recent added rechecks of ten previously successful outrankers to Dirty, Lazy and Stack respectively. Jump, Wait and Reserve could skip checks provably unable to pass. Jump refreshed all pending users at visited checks. Wait used Lazy. Reserve tried to maintain enough verified misses to skip 32 events after an uncertain check. The three Late arms used transferred start times.

## First crossings and delayed starts

All methods agreed with the corresponding Census stopping index on every seed and cadence. The delayed arms used an extra untimed Census from the same starting check. In this sample all delayed starts preceded the earliest observed crossing. They therefore captured the same 26 first successes per cadence as monitoring from the beginning. Seeds 69116 and 69125 failed to reach the target at all three cadences. This gives 1,092 successful and 84 unsuccessful timed attempts. Delayed starts have no general guarantee of preserving first crossings.

| Events per check | Late start index | Earliest crossing | Checks omitted per delayed arm over 28 seeds | Events processed per arm over 28 seeds |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,745 | 3,162 | 76,832 | 776,944 |
| 64 | 343 | 396 | 9,576 | 780,160 |
| 512 | 43 | 50 | 1,176 | 786,368 |

Each omitted prefix still paid for every update. These unmonitored checks are distinct from failures inferred using a valid upper bound. Coarser schedules can encounter a crossing later and run more training events.

## Primary comparisons

Positive percentages favor the first method. Savings use one minus the ratio of total milliseconds per success, counting failures in the numerator. The interval applies to replay time. Stream adds event preparation. Fit adds both preparation and historical model fitting, including generation of historical training triples. Faster counts paired time wins out of the 26 jointly successful starts. The final column requires at least 3% replay savings, a positive lower endpoint, no lost paired successes and at least 21 Census successes. All comparisons satisfied the last two conditions.

| Events | Comparison | Replay (%) | 99.7% interval (%) | Stream (%) | Fit (%) | Faster | Win |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8 | Wait vs Dirty | 11.08 | [9.59, 12.69] | 6.00 | 0.557 | 26 | Yes |
| 8 | Wait vs Stack | 7.22 | [4.96, 8.96] | 3.83 | 0.348 | 25 | Yes |
| 8 | Wait vs Jump | 2.07 | [0.16, 3.79] | 1.07 | 0.095 | 21 | No |
| 8 | Wait vs EagerWitness | 13.36 | [11.34, 16.25] | 7.32 | 0.688 | 26 | Yes |
| 8 | LateWait vs LateJump | 0.59 | [-3.74, 2.82] | 0.30 | 0.026 | 18 | No |
| 64 | Wait vs Dirty | 2.60 | [0.55, 4.51] | 1.34 | 0.119 | 22 | No |
| 64 | Wait vs Stack | 2.94 | [1.14, 4.40] | 1.52 | 0.135 | 23 | No |
| 64 | Wait vs Jump | 1.18 | [-0.56, 2.81] | 0.60 | 0.053 | 18 | No |
| 64 | Wait vs EagerWitness | 3.97 | [2.65, 5.50] | 2.06 | 0.184 | 25 | Yes |
| 64 | LateWait vs LateJump | 1.65 | [-0.13, 4.28] | 0.84 | 0.074 | 15 | No |
| 512 | Wait vs Dirty | 1.53 | [-0.71, 4.07] | 0.79 | 0.069 | 17 | No |
| 512 | Wait vs Stack | 2.88 | [-1.48, 11.58] | 1.49 | 0.132 | 15 | No |
| 512 | Wait vs Jump | 1.12 | [-1.05, 3.81] | 0.57 | 0.050 | 15 | No |
| 512 | Wait vs EagerWitness | 1.61 | [-0.37, 3.50] | 0.83 | 0.073 | 17 | No |
| 512 | LateWait vs LateJump | -2.65 | [-12.83, 1.68] | -1.35 | -0.118 | 13 | No |

The intervals use 50,000 paired whole-seed resamples with PCG64 seed 68217. All ratios were defined. The nominal Bonferroni family error budget for the 15 primary comparisons is 4.5%. The clock variants and comparisons below are descriptive.

## Where the work went

At eight events, Wait refreshed 80.57% fewer rows and scored 76.61% fewer competitor positions than Dirty. It refreshed 47.28% fewer rows than Jump, yet visited 88,830 checkpoints to Jump's 18,922. Jump's more complete refreshes reduced the number of unknown users and allowed it to certify a longer interval without another check. Against Dirty, the observed 11.08% replay saving fell to 6.00% after event preparation and 0.557% after charging a fresh catalog fit too.

**Wait and Lazy performed identical ranking work in all 84 paired trajectories.** Each pair agreed on first crossing, training events, refreshed rows, competitor positions and successful witness rechecks. Wait's calls plus inferred failures equaled Lazy's calls. Wait avoided 8,288, 392 and zero calls at the three cadences.

This identity follows from the stopping rule. Let h be verified hits and u the number of pending users. A rejected check with target T has slack T−1−h−u. Each update can increase h+u by at most one. At every check that Wait skips within that slack, Lazy would still have h+u below T, so it would return immediately without refreshing any row. Both process the same updates in the same order. They therefore have the same queue and verified counts when Wait next calls the checker. Skipping can remove the call overhead but cannot remove a ranking that Lazy would have performed.

Descriptive replay savings for Wait relative to Lazy were -1.56% [-3.48, 0.13], -0.47% [-1.95, 1.16] and 0.61% [-1.64, 3.59] at 8, 64 and 512 events respectively. The brackets use the same 99.7% paired percentile calculation. All three intervals include zero. At eight events, checking prior outrankers succeeded 104,948 times for EagerWitness, but the total scored positions fell by less than 1% relative to Dirty. Each failed witness test could require a fresh scan.

## Costs and work by arm

The first three numeric columns give **milliseconds per success** over 28 starts with 26 successes. Replay starts before computing movie popularity and includes order construction, model setup, quantization, training, invalidation, checking and native driver overhead. It ends at driver return. For Wait, popularity ordering cost 0.836, 0.819 and 0.824 ms per success across the three cadences. Model setup cost 0.110, 0.094 and 0.093 ms respectively.

The stream and fit columns cumulatively add the full shared event preparation and historical catalog cost per attempt. These costs averaged 6.861 and 146.365 ms per seed respectively. They can be shared in a deployment with an existing catalog. None of the columns charges the common pilot, data loading, compilation, teardown or audit. Checks, inferred failures, refreshed rows and millions of competitor positions are totals across all starts. Competitor positions include masked and repeat work. The target score is timed separately within the same replay clock.

### Every 8 events

| Arm | Replay | + stream | + stream and fit | Checks | Inferred | Rows | Pairs (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Census | 573.430 | 580.818 | 738.442 | 97,118 | 0 | 150,727,136 | 35277.951 |
| Rescan | 559.731 | 567.120 | 724.743 | 97,118 | 0 | 143,237,431 | 33872.256 |
| Dirty | 8.729 | 16.117 | 173.741 | 97,118 | 0 | 222,169 | 77.795 |
| EagerWitness | 8.958 | 16.347 | 173.970 | 97,118 | 0 | 222,169 | 77.223 |
| Lazy | 7.643 | 15.031 | 172.655 | 97,118 | 0 | 43,162 | 18.196 |
| Stack | 8.366 | 15.754 | 173.377 | 97,118 | 0 | 202,908 | 53.758 |
| Witness | 7.726 | 15.114 | 172.738 | 97,118 | 0 | 43,162 | 18.258 |
| Recent | 8.493 | 15.881 | 173.505 | 97,118 | 0 | 202,908 | 53.228 |
| Jump | 7.926 | 15.314 | 172.938 | 18,922 | 78,196 | 81,874 | 32.039 |
| Wait | 7.762 | 15.150 | 172.774 | 88,830 | 8,288 | 43,162 | 18.196 |
| Reserve | 7.667 | 15.056 | 172.679 | 51,374 | 45,744 | 45,253 | 18.841 |
| LateJump | 7.716 | 15.104 | 172.728 | 11,006 | 9,280 | 54,858 | 22.691 |
| LateWait | 7.671 | 15.059 | 172.683 | 20,286 | 0 | 41,500 | 17.672 |
| LateReserve | 7.719 | 15.108 | 172.731 | 15,850 | 4,436 | 43,293 | 18.202 |

### Every 64 events

| Arm | Replay | + stream | + stream and fit | Checks | Inferred | Rows | Pairs (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Census | 80.612 | 88.000 | 245.624 | 12,190 | 0 | 18,918,880 | 4447.286 |
| Rescan | 76.585 | 83.974 | 241.597 | 12,190 | 0 | 17,984,260 | 4271.394 |
| Dirty | 7.895 | 15.284 | 172.907 | 12,190 | 0 | 78,057 | 29.905 |
| EagerWitness | 8.008 | 15.396 | 173.020 | 12,190 | 0 | 78,057 | 29.903 |
| Lazy | 7.654 | 15.043 | 172.666 | 12,190 | 0 | 42,724 | 18.048 |
| Stack | 7.923 | 15.311 | 172.935 | 12,190 | 0 | 76,184 | 29.472 |
| Witness | 7.828 | 15.216 | 172.840 | 12,190 | 0 | 42,724 | 18.112 |
| Recent | 7.990 | 15.378 | 173.001 | 12,190 | 0 | 76,184 | 29.472 |
| Jump | 7.782 | 15.170 | 172.794 | 8,472 | 3,718 | 65,846 | 25.904 |
| Wait | 7.690 | 15.079 | 172.702 | 11,798 | 392 | 42,724 | 18.048 |
| Reserve | 7.744 | 15.133 | 172.756 | 11,798 | 392 | 44,341 | 18.563 |
| LateJump | 7.718 | 15.107 | 172.730 | 2,614 | 0 | 44,709 | 18.674 |
| LateWait | 7.591 | 14.979 | 172.603 | 2,614 | 0 | 41,077 | 17.524 |
| LateReserve | 7.825 | 15.213 | 172.836 | 2,614 | 0 | 42,379 | 17.955 |

### Every 512 events

| Arm | Replay | + stream | + stream and fit | Checks | Inferred | Rows | Pairs (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Census | 16.859 | 24.247 | 181.871 | 1,537 | 0 | 2,385,424 | 570.885 |
| Rescan | 19.875 | 27.264 | 184.887 | 1,537 | 0 | 2,270,154 | 548.792 |
| Dirty | 7.814 | 15.202 | 172.826 | 1,537 | 0 | 48,825 | 20.640 |
| EagerWitness | 7.820 | 15.209 | 172.832 | 1,537 | 0 | 48,825 | 20.698 |
| Lazy | 7.741 | 15.130 | 172.753 | 1,537 | 0 | 42,426 | 18.029 |
| Stack | 7.923 | 15.311 | 172.935 | 1,537 | 0 | 48,167 | 20.434 |
| Witness | 7.844 | 15.232 | 172.855 | 1,537 | 0 | 42,426 | 18.093 |
| Recent | 7.855 | 15.243 | 172.867 | 1,537 | 0 | 48,167 | 20.492 |
| Jump | 7.782 | 15.170 | 172.793 | 1,537 | 0 | 48,825 | 20.640 |
| Wait | 7.695 | 15.083 | 172.706 | 1,537 | 0 | 42,426 | 18.029 |
| Reserve | 7.780 | 15.168 | 172.792 | 1,537 | 0 | 43,278 | 18.387 |
| LateJump | 7.688 | 15.076 | 172.700 | 361 | 0 | 41,881 | 17.948 |
| LateWait | 7.891 | 15.280 | 172.903 | 361 | 0 | 40,876 | 17.521 |
| LateReserve | 7.988 | 15.376 | 173.000 | 361 | 0 | 41,443 | 17.773 |

Rescan at 512 events includes a 101.309 ms attempt on seed 69102. The median attempt took 15.120 ms. The slow attempt remains in all totals. A lower operation count need not yield a lower measured total.

## Limits and reproduction

This is an offline replay on one Apple silicon machine. The user panel was selected using later activity, includes users before their first event and uses fixed future labels. Tied timestamps and a known item universe further limit transfer to live traffic. Both experiments reuse MovieLens 1M and can include the same people and items. The result is conditional on a frozen item catalog. Changing movie vectors can invalidate many users at once. The paired intervals describe seed and timing variation here and omit variation from a new cohort, machine, drift or pilot. Census shares the native scoring implementation with the methods, so the agreement check can miss common mistakes.

Run the following commands from this directory to check receipts, reconstruct costs and reproduce intervals without fitting models or loading ratings. The [protocol](ONLINE.md) gives separate instructions for a fresh replay and links to the dataset attribution and use conditions.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis_online.py
~~~


## How much more work could be avoided?

After evaluation we reconstructed every version from the pinned archive and the recorded seeds. We refreshed only the user touched by each event. The change in the exact total then determines that user's new binary answer. The first crossing, eager changed-user totals and queue replay agree with the receipts on all 84 paths.

The [interval covering proof](ORACLE.md) describes an offline planner that knows each version's label and expiration time. It still has to buy the certificates. The following counts sum over 28 paths at each cadence.

| Events | Eager | Wait or Lazy | Minimum | Excess misses before pass | Excess hit reads | Misses on pass | Removable share of Wait |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 222,169 | 43,162 | 40,152 | 2,451 | 541 | 18 | 6.97% |
| 64 | 78,057 | 42,724 | 39,787 | 2,376 | 500 | 61 | 6.87% |
| 512 | 48,825 | 42,426 | 39,322 | 2,223 | 493 | 388 | 7.32% |

The three excess columns sum to the gap. Subtract the minimum miss cover from misses bought at failed checks, and subtract the minimum hit cover from all hits bought. Misses bought during a passing check cannot help either cover. All three differences are nonnegative. The largest one measures the price of refreshing misses that expire before they are needed again. Even a planner with foresight could remove only about seven percent of refreshes. This says nothing about accelerating each refresh or changing what constitutes a certificate.

Run `python oracle.py` for aggregates from [bounds.json](bounds.json). Run `python oracle.py /path/to/ml-1m.zip /tmp/new-bounds.json` to rebuild them on matching hardware. The [tests](test_oracle.py) enumerate small query histories independently of the greedy solver.
