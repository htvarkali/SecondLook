# Decision study protocol

This is the prospective specification for the five Boolean settings. The implementation and selected policy parameters must be committed and reviewed before opening the evaluation split. Record revisions or departures in deviations.md. The code-readable constants are in [study.json](../configs/study.json).

## Population and splits

Train fully connected sigmoid networks, including biases, on all binary inputs and their parity labels. Use the mean of squared output errors, full-batch gradient descent, learning rate 1, and float64. Every parameter is independent uniform on [−R,R]. An attempt succeeds on the first update count T with loss strictly below 0.01, including at the deadline. If never solved, T is infinite. All later observations of a solved attempt are unavailable to a deployed rule.

| Setup | R | Deadline | Pilot failures by 20,000 |
|---|---:|---:|---:|
| XOR 2-2-1 | 1 | 20,000 | 33/200 |
| XOR 2-3-1 | 4 | 20,000 | 27/200 |
| XOR 2-4-1 | 8 | 20,000 | 59/200 |
| Parity 3-3-1 | 4 | 40,000 | 82/200 |
| Parity 3-4-1 | 4 | 40,000 | 35/200 |

These settings were selected from prior screens. The parity counts use the shorter screening horizon. No screened or previously inspected starts enter the new sample. Draw arrays in C order with NumPy default_rng(SeedSequence([20261229, split, setup])). Setup indices start at zero in table order. Split 0 has 2,000 development starts per setup. Fit on the first 1,200 and choose the policy on the last 800, without refitting. Split 1 has 2,000 untouched starts per setup. This gives approximately 20 events per percentage point of incidence and at most 1.12 percentage points of binomial standard error per rate. It is not a power guarantee for a ratio. Split 2 is a shift check for the four wider models, 500 new starts each at R=1. Apply the same fitted rules without retuning.

## Predictors

The binary target is failure by the deadline. Use scikit-learn random forests with 256 trees, minimum leaf size 5, random_state=0, other parameters at defaults. Learn and score warnings only on survivors at their checkpoint. For a one-class training sample use the observed constant. Never score one-class ROC AUC. The cheap pair is log loss and log (gradient norm + 1e−12).

| Rule | Features | Decision time | Surcharge |
|---|---|---:|---:|
| Timeout | No predictor | — | 0 |
| Matched | Cheap pair | 100 | 0 |
| History | Cheap pairs every 10 updates from 0 through 100 | 100 | 0 |
| Late | Cheap pairs every 100 updates from 0 through 1,000 | 1,000 | 0 |
| Curvature | Matched plus smallest, second-smallest, largest Hessian eigenvalues and trace | 100 | 2p |
| Width | Curvature plus the m-th smallest eigenvalue for hidden width m | 100 | 2p |
| Weights | Full parameter vector | 100 | 0 |
| Tangent | Finite-time exponents, log singular values of the ordered product of (I − Hessian) for updates 0 to 99, divided by 100. Floor singular values at 1e−15. | 100 | 100 × 2p |

The duplicate width feature when m=2 contains no additional information. Treat it as a control. Tangent is an independent diagnostic baseline. For secondary transfer tests train Matched and a scale-normalized Curvature on the first setup only. Divide spectral features, including trace, by the maximum absolute eigenvalue, floored at 1e−12. Freeze the source thresholds and cutoff. Apply to each of the four other primary setups, with the target's p used for pricing.

## Policy and accounting

Let p be the parameter count. Compare repeated independent attempts. Use candidate cutoffs 1,000 through 8,000 in increments of 100, plus 10,000, 15,000, 20,000 and the deadline, sorted and deduplicated. For each predictor use the 40 equally spaced empirical quantiles from 0.20 to 0.98 of tuning scores among survivors (linear interpolation), followed by 2 meaning never warn. Use 2 alone if no survivors. A score at least the threshold triggers restart. First-hit success through the checkpoint takes precedence. At a cutoff equal to the checkpoint skip the warning and do not charge the diagnostic.

Minimize total attempt cost divided by total successes on tuning starts. A zero denominator has infinite cost. Break ties by threshold order then shorter cutoff. If no feasible pair exists use the full deadline without a warning. Record the selected threshold and cutoff. For any evaluated sample with zero solves report the ratio as undefined and do not count it as evidence of benefit.

An ordinary update costs one gradient equivalent. Stop at the earliest of the first hit, warning, and cutoff. Charge additional diagnostics only when reached. A single Hessian costs 2p by assumption. For Tangent, charge 2p per Hessian actually taken from updates 0 through 99. No inference, matrix-product, eigensolver, initialization, or validation overhead is included in this proxy. Benchmark actual derivative overhead separately. For frozen Curvature also report free diagnostics, a measured price, and the break-even surcharge against Timeout and Matched. These are sensitivity analyses, not alternative training objectives.

## Inference

The primary contrast is 100 × (Curvature cost per solve / Timeout cost per solve − 1). The key incremental contrast replaces Timeout with Matched. Form paired percentile intervals using 5,000 bootstrap resamples of independent evaluation starts per setting, reusing indices for all methods. Use 99.5% intervals (quantiles .0025 and .9975) for the ten planned contrasts to target 95% simultaneous coverage by Bonferroni. Bootstrap coverage is approximate and conditional on the fitted rules. Omit inference for undefined ratios. No sign-based tuning or changes after evaluation.

Count evidence of lower cost only where the upper bound is negative. At least four of five such settings support a broad claim within this family for that contrast, one to three support a restricted claim and zero provide no support. Require both contrasts in the same settings for an incremental practical claim. Report all five results. Comparisons with history, weights, late, width, tangent, transfer, pricing and low-radius checks are descriptive. Also report AUC among survivors, warnings on runs that would ultimately solve, success rates and the fraction of starts measured. No ranking claims beyond the settings studied.
