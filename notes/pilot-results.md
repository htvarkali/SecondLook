# Historical XOR prediction pilot

Claude ran the original pilot on December 29, 2026. Codex supplied a separate 200-start archive for a follow-up check. These exploratory results motivated the [main decision study](experiment-plan.md). The tables below record the historical prediction analysis. They use final loss and omit measurement costs. See the [pilot reproduction commands](../src/README.md).

## Design

A 2–2–1 sigmoid network with nine parameters trained for 20,000 full-batch gradient steps on XOR. Failure meant final mean squared error at least 0.01. The pilot paired each of three radii (1, 2 and 4) with learning rates 0.5, 1, 2 and 5. Weights and biases started uniformly in $[-R,R]$. The generator reset to seed 0 for each setting, reusing each batch of 1,000 starts across learning rates. The archive's `seed` column identifies the row within a batch.

The pilot recorded exact Hessian eigenvalues every ten steps from 0 to 1,000. The random forest used eleven checkpoints through the indicated horizon. Curvature features were the two smallest eigenvalues, the largest eigenvalue and the trace. Five-fold cross-validation estimated ROC AUC within each of six selected settings.

Across the four learning rates, the [12,000 archived runs](../data/claude_xor_12000_runs.csv) gave failure rates of 17.0–17.5% at radius 1, 32.1–33.6% at radius 2 and 45.7–50.3% at radius 4.

## Cross-validation at radius 1 and learning rate 1

| Steps observed | Loss | Loss + gradient norm | Loss + gradient norm + curvature |
|---|---:|---:|---:|
| 100 | 0.600 | 0.589 | 0.869 |
| 300 | 0.576 | 0.590 | 0.922 |
| 500 | 0.647 | 0.707 | 0.952 |
| 1,000 | 0.948 | 0.956 | 0.989 |

The pilot also compared curvature with per-example outputs, weights and longer histories at radii 2 and 4. At radius 2 and learning rate 1, loss and gradient norm through step 500 scored 0.921, close to the curvature model's 0.913 at step 300. These comparisons informed feature selection.

## Follow-up on 200 archived starts

The [second archive](../data/codex_xor_200_seeds.csv) has 101 checkpoints per start and 33 failures. Seed 0 shared the first starting point of the radius-1 training batch. Excluding that point from fitting left 999 training examples. The table reports ROC AUC on the 200 starts at learning rate 1. Gains use unrounded AUCs.

| Steps observed | Loss | Loss + gradient norm | With curvature | AUC gain over loss + gradient norm (95% interval) |
|---|---:|---:|---:|---:|
| 100 | 0.615 | 0.626 | 0.866 | +0.240 (0.133 to 0.352) |
| 300 | 0.575 | 0.540 | 0.919 | +0.378 (0.259 to 0.495) |
| 500 | 0.647 | 0.694 | 0.950 | +0.255 (0.142 to 0.374) |
| 1,000 | 0.913 | 0.952 | 0.989 | +0.037 (0.008 to 0.075) |

At step 300, the 40 highest scores included 24 of 33 failures with curvature and 8 using loss and gradient norm alone. Ranking by the negated second-smallest eigenvalue alone gave AUC 0.797 at step 100 and 0.401 at step 500.

The intervals resample positive and negative cases separately with the fitted models fixed. They omit fitting uncertainty and adjustment for multiple comparisons. The [restart pilot](../results/restart_value.csv) reused these 200 starts. Its policy comparisons and the tables above are exploratory evidence from one architecture.
