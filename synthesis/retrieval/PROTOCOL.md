# MovieLens full-catalog screening protocol

This is a prospective test of exact validation during training on a new workload. It asks whether rejecting both individual queries and whole checkpoints can pay for **all** ranking and selection costs. It does not test the minimax turnover theorem. Unlike reordering the same failed batch, ruling out one user can remove thousands of dot products. A positive result transfers only to the defined metric, serving model, hardware and cadence.

## Data and training

Use the unmodified [MovieLens 1M archive](https://files.grouplens.org/datasets/movielens/ml-1m.zip) identified in data_rank.py under [GroupLens conditions](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). We acknowledge F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM TiiS 5(4), Article 19. Research use only. No redistribution of the archive, ratings, user records or embeddings and no endorsement implied.

A rating of at least four counts as positive. For users with ten or more positives, hold out the last positive, breaking timestamp ties by largest movie ID. Use every rated movie as a candidate, masking training positives and the held-out item itself as competitors. No sampled test negatives. PCG64 seed 617040 permutes eligible users, with the first third rounded down for development and the remainder for evaluation. Shared training interactions exclude both sets of holdouts. This tests seed transfer and a new user panel on the same corpus. It does not simulate serving strictly forward in calendar time.

Use the [BPR](https://arxiv.org/abs/1205.2618) pairwise logistic objective with 32-dimensional factors, no biases, uniform initialization with standard deviation 0.1, penalty gradient 0.001 per touched parameter and a single sequential CPU SGD stream. Each epoch shuffles positives once and samples uniform negatives excluding training positives only. Check every floor(training pairs / 2) updates for 16 checks. At validation use an explicitly quantized serving model, multiplying factors by 128, rounding ties to even and clipping to ±127. Lower movie ID wins ties. All dot products and partial sums have magnitude at most 516128 and use integer arithmetic or exact integer-valued float32 operations. No guarantee concerns unquantized ranks.

## Decision and methods

Pass iff at least T users have their holdout in the top ten. After the tenth eligible outranker a user is a certain miss. Observing T hits or more than n−T misses decides a checkpoint. Similar per-user rejection exists in [reverse inner-product search](https://arxiv.org/abs/2110.07131). Here the outer decision also matters. Require exact agreement against a separate uninterrupted, full-depth, staged pass for every visited checkpoint. Compare all exact counts when returned, including single-matrix Full. Treat any disagreement as a failed study. Synthetic tests cover the scoring logic. The reference shares native code, so agreement alone cannot exclude common bugs.

All scorers build their masks and score targets. Matrix modes use single-thread Accelerate with row tiles of up to 256. Row modes use integer SIMD and can break at small vector boundaries. All methods charge ranking, ordering, mask packing and every conversion. Raw uses catalog order. Otherwise order movies by decreasing training count, ties by increasing ID.

* Full scores the entire matrix in catalog order. RawRow and Row scan users with early exits within users and across users.
* RawDouble and Double use depths 64, 128, 256, 512, 1024, 2048, end. Drop certified misses at each depth. Reject when fewer than T users survive.
* Single optimizes up to one intermediate depth with both shortcuts. Inner optimizes all depths with only the per-user shortcut. Nested optimizes all depths with both. Priority uses the Nested depths (128 and end if only one), sorting remaining users before the last stage by decreasing outranker count then increasing target score then query index, buying 32 rows at a time with both decision exits.
* Flex uses the cheapest estimated popular-order action per checkpoint from Row, Double, Single, Inner, Nested and Priority, or constant Nested or Priority if cheaper overall. Reuse of a control counts as reuse. A Flex victory alone cannot identify a new algorithmic effect. Compare Nested with Inner separately and report policies and billed work.
* Late and Subset optimize a single choice among all seven controls through Inner plus respectively any suffix or any nonempty mask of checkpoints. FlexLate and FlexSubset do the same for the three Flex candidates. Every plan stops at the first observed pass or trains to the horizon on failure. Preserve every pilot success. These four arms may miss the first crossing. Report lost successes and delays separately.

For fixed movie order, let S(a) count users whose tenth eligible outranker occurs after position a, including hits with infinite position. S(a) is independent of earlier cuts. On the grid in study.py the proxy for an edge from a to b is S(a)(b−a+64)+32768, zero for a rejected checkpoint with outer stopping. The constants are heuristic. Average over pilot paths and checkpoints, then minimize additive cost by shortest path. This is exact for the stated proxy by conditioning on the preceding cut, with complexity quadratic in grid size after aggregating S and active frequencies. It need not minimize seconds. The implementation averages the traces directly for each edge. Ordered batch dynamic programming has [precedents](https://optimization-online.org/wp-content/uploads/2024/06/sequential_batch_testing.pdf).

## Freeze and analysis

Publish this design before real training. Select learning rate 0.02, 0.06 or 0.12 by mean hits on the final four checks of seeds 61101–2. From eight other starts 62100–7 set pilot T to the larger of one and floor(85% of the largest checkpoint median hit count). Transfer the fraction to evaluation with upward rounding. No claim of application-optimal accuracy. On each pilot trajectory time all base actions twice per check in shuffled order. Estimate deployment time by charging setup once, measured training and mean scoring time scaled by the panel-size ratio. Search the 16 suffixes and 65,535 masks by total ns per success. Keep measured tuning cost separate. Publish pilot.json before opening evaluation. Do not retune on evaluation.

Run 28 matched seeds 63100–27 in two randomized Williams squares, all 14 arms on the same pre-generated stream per seed. Record wall ns from model construction to the decision including Python overhead, excluding object disposal, data loading, compilation, reference runs, logs and pre-generation of the common training stream. Report a second clock charging the entire stream construction per attempt and a conservative sensitivity charging Flex the entire policy pilot while controls receive free selection. Report the common rate search separately. Run single-threaded on this Apple silicon machine on mains power. Retain slow blocks. No outlier deletion or replacement. Record technical interruptions separately.

The main estimand is one minus the ratio of total time per success, counting failed starts. Primary comparisons are Flex versus all seven first-crossing controls and FlexLate versus Late and FlexSubset versus Subset under relaxed timing. Report all arms even on failure. Use 50,000 paired whole-seed percentile bootstrap draws (PCG64 seed 66117), two-sided 99.5% intervals per comparison (Bonferroni family error at most 4.5% **nominal** for nine contrasts). Treat undefined resampled ratios as unbounded. A win requires at least 3% point savings, positive lower endpoint, no lost paired successes and at least 21 Full successes. Require every respective comparison for a family claim. Report policy equality and first-crossing differences even if the clock passes. Also report the strongest observed control per family without treating post-selection as a new test. Intervals reflect starts and this run's timing variation, not new hardware, panels, tuning or serial drift. Mechanism contrasts and other sensitivities are descriptive.

## Reproduction

Use Apple silicon, macOS 15 or later, clang++ with Accelerate, Python 3.12 and NumPy. Run here with paths to a local archive and fresh outputs. Do not overwrite the locked evidence.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest test_study test_rank test_data_rank
python study.py develop /path/to/ml-1m.zip /tmp/new-pilot.json
python study.py evaluate /path/to/ml-1m.zip /tmp/new-runs.jsonl --pilot /tmp/new-pilot.json
~~~

A new pilot can yield a different policy. Pass the archived pilot to reproduce its choices on a matching environment. Raw receipts contain aggregate counts, identifiers of simulated runs and timings only.
