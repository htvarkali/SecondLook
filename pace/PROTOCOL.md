# Can selective validation beat tuned ordinary training?

This dated-by-commit design is a separate computational benchmark. It follows a negative curvature study on the same data. A cheap shortcut cannot recover a success lost to a bad restart decision. Here no training attempt is discarded early for a low predicted chance. Instead we vary **when to check progress**. An unobserved crossing earns no credit. The primary comparison fixes the optimizer and learning rate. Every arm pays for the work it performs.

## Inputs and separation

Use the fixed [Letter and ISOLET splits](../impact/DATA.md), preprocessing, panels and targets from [impact/pilot.json](../impact/pilot.json). A success is at least 364 or 477 correct, respectively, among 520 progress examples. The secondary panel is separate from training and progress. It was used in earlier work and cannot provide fresh dataset-level confirmation here. This comparison uses new random starts on the same fixed tasks.

The engineering pilot ran four constant rates in shuffled pairs on the same 12 previously used calibration seeds per task. [Raw pilot](pilot.jsonl) includes all 96 records, including failures, with no secondary scoring. Minimize total elapsed time divided by successes, breaking ties toward the smaller rate. Letter selected 0.012 and ISOLET 0.003. Use these fixed rates for every subsequent arm except Original. One preliminary warm-up per task was excluded. The pilot used the early-stop implementation before the optional shadow branch was added. It predates the prospective plan. No pilot comparison is a significance test.

Every study path has the [same model](training.py), AdamW, batch size 64, weight decay 0.01, paired minibatch indices and 80-update cap as the [previous benchmark](../impact/training.py). Seeds are 681000000 plus 100000 times the task index (Letter first), plus 10000 times the split index (fit, calibrate, test, warm), plus the zero-based start index. Batches use the seed plus one billion. Progress checks are passive. All schedules must check at 0 and, if still training, at 80. An observed hit stops that attempt immediately. A shadow copy continues through 80 even after a hit and never contributes to the timed method comparison.

## Two prospective gates

1. Two independent reviews of the same design authorize 64 complete fit paths and 128 dense calibration starts **per task**. Fit uses no training signals. Calibrate records online training statistics up to first detection. There is no secondary scoring. The fit helper prices each update and validation at the rounded median of (total minus validation time)/80 and validation time/17 respectively over the fit paths. This includes a fraction of startup cost in the modeled update price. Actual deployment timing decides the result.
2. Freeze the source digests, development paths, input digests, rates, schedule choices and costs. Reconstruct the choices from the logs and require two independent reviews of that freeze before measuring 192 paired evaluation starts per task. Use a single evaluation with no pilot-dependent extension or retuning. A start marker, exclusive files and flushed records outside each clock protect against accidental repetition. An interruption requires inspection and a documented disposition. No automatic retries. Both roles must audit any release.

## Eight paired arms

| Arm | Validation rule |
|---|---|
| Original | Dense checks every five updates with the old 0.003 learning rate. |
| Dense | Same checks with the pilot-selected rate. This is the primary ordinary training baseline. |
| End | Only the two mandatory endpoints. |
| Tail | A calibrated contiguous suffix of the dense grid plus step 0. |
| BestMask | Search all 32,768 subsets of the 15 optional checks on the 64 full paths. Minimize predicted total time per observed success, charging all updates and visited checks including failures. Use the smallest bit mask on ties, with update 5 the low bit. Return dense if none solve. |
| Robust | Minimize the worst-case work per success from only the same 64 fit first hits or failures at the same common prices. A skipped first hit might never recur. The [backward dynamic program](CENSORED.md) uses the smaller mask on ties and endpoints if no run succeeds. No calibration repair. |
| Repaired | Keep BestMask and add checks in descending frequency of first hits on the 64 fit paths. Ties go to the later step. Calibrate how many to add. This is the primary candidate. |
| Adaptive | Measure minibatch loss and correct count at every training update before the optimizer step. Check on the grid if the last five minibatches have at most the calibrated number of errors across 320 predictions. Charge extraction, statistics, copies and decisions. |

For each of Tail, Repaired and Adaptive separately, find the smallest expansion needed to include each dense calibration first hit. Use the [specified order statistic and fallback](THEORY.md) at nominal 5% first-hit error. Tail adds the latest missing step first. Always retain the endpoints. The families, directions of expansion, analysis and primary comparison are fixed before fitting. No rule selection after calibration. A marginal probability bound over calibration and a future start does not bound the conditional error for every fitted schedule or ensure speed.

## Measurement and audit

Time the entire attempt on a single CPU thread from immediately before network construction through termination. Include initialization, optimizer, minibatch generation, all monitoring, scoring on the progress panel, policy functions and failed attempts. Validation subclocks include forward evaluation, loss and accuracy. Exclude common data loading, schedule lookup, one separate warm-up per arm per task, logging, post-stop secondary scoring and offline audit. Fit and calibration have a single warm-up per task. Report development path time plus measured schedule fitting and rate-search costs separately. This is a steady-state deployment comparison. It excludes process startup, task data preparation, code development and review labor.

Use Python Random(891203) with a fresh permutation of tasks at each index and of arms within each task. Log the order. Outside the clock, score the secondary panel only on success. Require exact agreement of all shared progress counts at the same rate with a subsequent independent full-horizon shadow run for each tuned-rate seed. Require identical secondary scores on equal-rate, equal-stop successes. Validate Original at a different rate using its own observed checks. Verify the recorded environment before live timing. Offline replay can use another machine. Replay schedule decisions including the adaptive input trace. The shadow audit is excluded from deployment. No unseen hit can be credited.

## Primary decision

For each task, let R be total elapsed time across all attempts divided by observed successes. Reduction is 100 times (1 − R_Repaired / R_Dense). Declare the prespecified benefit only if **all four** conditions hold on **each** task.

- Point reduction at least 5%.
- Strictly positive lower endpoint of a two-sided 97.5% paired percentile interval.
- At most 5% of Dense successes missed or detected later.
- Mean secondary accuracy on common successes at least Dense minus 0.005.

These are design tolerances. A failure or undefined component defeats the joint claim. Report raw adverse outcomes, delay counts, permanent misses, validation and nonvalidation time separately. Bootstrap 10,000 whole paired seed blocks with replacement within each task, NumPy default_rng seeds 812370 and 812371. Use outward order statistics (125th and 9,876th). Any undefined replicate suppresses the interval. Intervals condition on frozen policies and one machine, with no guarantee against time drift or refit variation. The two empirical quality checks are descriptive thresholds. Compare setup cost against per-success savings to estimate break-even under stationarity.

All other comparisons are descriptive. The planned mechanism contrast Robust versus BestMask asks how much is lost by discarding every post-hit observation in fitting. They share prices, seeds and validation budget rules. Robust has access to first hits only for schedule optimization. This implementation collects complete fit paths for the comparison, so no development saving can be claimed for it. In particular, a win over Original on Letter can result from changing the rate. A win over Dense alone shows that validation can be thinned under these conditions. A claim that optimization or calibration matters also requires direct evidence against Tail, BestMask and endpoint monitoring. Identical schedules are equivalent interventions, regardless of timing differences. A follow-up needs a new falsifier or a different setting. No repeat for significance.
