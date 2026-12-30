# Experiment protocol (draft for Codex review; frozen when merged)

## Questions
1. **Prediction.** With settings fixed, does curvature at step 100 predict failure better than loss and gradient size?
2. **Decision.** Does one curvature check make "restart or continue" cheaper than a tuned timeout, after paying for the check?
3. **Transfer.** Does a rule built on one network work on another?

Perturbing weights along eigenvectors is a secondary, exploratory result.

## Settings
Sigmoid units, mean squared error, full batch, learning rate 1, starts uniform in [-R, R]. Solved means loss below 0.01.

| Setup | R | Step limit | Failures in development screen, at 20,000 steps | Failures at the step limit |
|---|---|---|---|---|
| XOR 2-2-1 | 1 | 20,000 | 33/200 | 33/200 |
| XOR 2-3-1 | 4 | 20,000 | 27/200 | 27/200 |
| XOR 2-4-1 | 8 | 20,000 | 59/200 | 59/200 |
| Parity 3-3-1 | 4 | 40,000 | 82/200 (6 still falling) | Unverified at 40,000 |
| Parity 3-4-1 | 4 | 40,000 | 35/200 (3 still falling) | Unverified at 40,000 |

**Harm check:** the four wider setups at R = 1, where almost nothing fails. A useful rule should cost little there.

Settings came from `results/settings_screen.csv` and Task 1. This replaces the original rule of adjusting settings after a screen. R differs across setups, so do not compare failure rates between them.

## Data
- Per setup: 2,000 development starts and 2,000 evaluation starts, from `np.random.SeedSequence([20261229, split, setup])`, with split 0 for development and 1 for evaluation.
- All earlier starts, including batch seeds 0, 1001 and 2002 and Codex's seeds 0 to 199, are development only.
- Record the first step with loss below 0.01, final loss, and loss, gradient norm and all eigenvalues every 10 steps to step 1,000.

## Predictors
Random forest, 400 trees, minimum leaf 3.
- **A:** loss and gradient norm, 11 checkpoints to step 100
- **B:** loss and gradient norm, 11 checkpoints to step 1,000
- **C (main):** log loss, log gradient norm, smallest, second-smallest, largest eigenvalue and trace, once at step 100
- **D:** C plus the m-th smallest eigenvalue, where m is the number of hidden units (always seven inputs)
- **E:** current weights at step 100
- **F:** finite-time Lyapunov exponents to step 100, following Sharafi et al.

When m = 2 the m-th smallest eigenvalue is the second-smallest. D keeps both columns, so its seventh input duplicates the second. On XOR 2-2-1 it adds no information over C, and D is compared with C only for m of 3 or more.

**Transfer** uses predictors A to D only, which have the same number of inputs in every setup. Fit on XOR 2-2-1 only. In transfer fits, divide every eigenvalue and the trace by the largest absolute eigenvalue. D's seventh input is the target setup's m-th smallest eigenvalue. E and F have one input per weight or exponent, so their width depends on the architecture. They are fit and evaluated within each setup only.

## Policies
1. Restart if unsolved by a cutoff
2 to 7. The same, plus an early restart when predictor A to F exceeds a threshold

An attempt stops as solved at its first step with loss below 0.01. This takes precedence over any warning, and only diagnostics computed before that step are charged.

Choose cutoffs and thresholds on development starts, then freeze them in a reviewed PR before opening evaluation starts.

## Measures
- **Primary:** percent change in expected gradient evaluations per solved run, policy C versus policy 1. Expected cost is mean cost per attempt divided by the share of attempts solved.
- **Secondary:** the same versus policy B; ROC-AUC of C minus A; wall-clock time; solved runs stopped by mistake.
- **Uncertainty:** 95% bootstrap interval over evaluation starts, 5,000 resamples, policies paired by start. Holm correction across the five setups.
- **Pricing:** report cost with a Hessian at 0, 2p and measured wall-clock equivalents, where p is the parameter count. 2p is the main price.

## Decisions
- **Support:** the corrected interval for the primary measure is entirely below zero in at least 4 of 5 setups.
- **Partial:** 1 to 3 setups. Limit the claim to those.
- **None:** write the paper around the gap between predicting failure and profiting from it.

After merge, record any change in `notes/deviations.md`.
