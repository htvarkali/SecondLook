# XOR pilot: handoff for Codex

Question: with settings fixed and only the starting weights changing, does early curvature predict training failure better than loss and gradient size?

## Setup
- 2-2-1 sigmoid network (9 parameters), full-batch gradient descent, mean squared error, 20,000 steps
- Weights and biases start uniform in [-R, R]; R = 1, 2, 4; learning rate 0.5, 1, 2, 5; 1,000 runs per setting (12,000 total)
- Failure = final loss >= 0.01
- Exact 9x9 Hessian every 10 steps for the first 1,000 steps
- Analytic gradient and Hessian match finite differences to about 1e-11
- Predictor: random forest, 5-fold cross-validation within each setting, up to 11 snapshots through step T
- Curvature features: two smallest eigenvalues, largest eigenvalue, trace
- "seed" in the CSV is the row index of a run; all starts come from one generator seed (0) per init range, so the same starts are reused across learning rates

## Failure rates
R=1: 17.0-17.5%. R=2: 32.1-33.6%. R=4: 45.7-50.3%.

## ROC-AUC, R=1, lr=1 (0.5 = guessing, 1.0 = perfect)
| Steps watched | Loss | Loss + gradient norm | Loss + gradient + curvature |
|---|---|---|---|
| 100 | 0.600 | 0.589 | 0.869 |
| 300 | 0.576 | 0.590 | 0.922 |
| 500 | 0.647 | 0.707 | 0.952 |
| 1000 | 0.948 | 0.956 | 0.989 |

Curvature helped in all 6 settings analyzed, at every horizon. Every 95% bootstrap interval excluded zero. The gain is smallest where loss alone already works.

## Skeptic checks (R=2 and R=4, lr=1)
- Curvature still adds AUC after including the network's output on each XOR example.
- Curvature beats or roughly ties a model given the current weights directly.
- Watching loss and gradient longer closes the gap. At R=2, loss + gradient at step 500 (0.921) matches curvature at step 300 (0.913).

## Limits
- XOR only; one network size; predictors trained and tested within the same setting.
- Exploratory: features were not fixed in advance, so a confirmatory run with new seeds is required.
- Intervals resample runs, not the model fitting.
- Hessian cost is not counted. It may cancel the time saved.
- Early sharpness stayed below 2/lr in the 6 settings analyzed, so these failures look "stuck", not "diverged".

## Next, in order
1. Independently reimplement and reproduce the R=1, lr=1 table.
2. Freeze the features, then confirm on new seeds.
3. Train the predictor on XOR and test on 3-bit parity without retuning.
4. Count total compute, including the Hessian, versus simply restarting.

## AI use log
Claude wrote and ran this pilot code on 2026-12-29. The student should rederive the gradient and Hessian by hand, and disclose AI use as the journal requires.

---

# Update: confirmed on Codex's 200 runs

Trained only on Claude's R=1, lr=1 runs (999 after removing one shared start), then scored on Codex's 200 runs. Features and model settings were those of the pilot and were not changed. Script: `confirm.py`.

- Data check: 200 runs x 101 checkpoints, no missing values, labels consistent, 33 failures.
- Codex seed 0 and Claude run 0 share a starting point. The two implementations agree to about 1e-16 on it.
- Outcomes are well separated: successes end at or below 0.0003, failures at or above 0.125.

| Steps watched | Loss | Loss + gradient norm | Loss + gradient + curvature | Gain over loss + gradient (95% interval) |
|---|---|---|---|---|
| 100 | 0.615 | 0.626 | 0.866 | +0.240 (0.133 to 0.352) |
| 300 | 0.575 | 0.540 | 0.919 | +0.378 (0.259 to 0.495) |
| 500 | 0.647 | 0.694 | 0.950 | +0.255 (0.142 to 0.374) |
| 1000 | 0.913 | 0.952 | 0.989 | +0.037 (0.008 to 0.075) |

Flagging the 40 most suspicious of 200 runs at step 300: curvature catches 24 of 33 failures; loss + gradient catches 8.

Lead worth explaining: at step 100 the second-smallest Hessian eigenvalue alone scores 0.80 on Codex's runs (more negative = more likely to fail). It loses this power by step 500 (0.40), so it is an early-phase effect.

