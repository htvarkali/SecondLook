# Curvature research review

Start with [the research memo](RESEARCH.md), [the mathematical draft](THEORY.md) and [the endpoint comparison](../../results/curvature/endpoints.csv). These are exploratory replays of existing starts. The confirmatory study remains in planning.

[Download the original self-contained review package](../../artifacts/Curvature-Review.zip) to share the exact snapshot, including the inputs and the original standalone scripts. For development, use the [repository scripts](../../src/curvature) and [results](../../results/curvature).

## Reproduction

Run from the repository root with Python 3.12. The scripts run offline once the two pinned dependencies are installed. The final command compares all regenerated results with the committed versions. Numerical rounding and eigenvector signs can vary across platforms.

```sh
python3 -m pip install -r src/curvature/requirements.txt
python3 -B src/curvature/reproduce.py
git diff --exit-code -- results/curvature
```

This command reuses both [archived pilot CSVs](../../data) and [the original network implementation](../../src/gen.py). The [Task 1 summary](https://github.com/htvarkali/early-curvature/blob/547ac9034f7f419f5a0d14280707a08ab681ff7b/results/task1_failure_rates.csv) supplies context for the research plan and is also in the ZIP. Its four groups of 200 runs are separate from the 200 XOR starts replayed here.

| Script | Output | Interpretation |
|---|---|---|
| [check_pilot.py](../../src/curvature/check_pilot.py) | [learning_rates.csv](../../results/curvature/learning_rates.csv) | Counts matched starts by initialization range across four learning rates. |
| [check_pilot.py](../../src/curvature/check_pilot.py) | [paired_effects.csv](../../results/curvature/paired_effects.csv), [per_start.csv](../../results/curvature/per_start.csv) | Checkpoints 100 and 300. Three radii. Horizons count updates after the action. Both opposite signs and unchanged training are evaluated. |
| [endpoint.py](../../src/curvature/endpoint.py) | [endpoints.csv](../../results/curvature/endpoints.csv), [endpoints_by_start.csv](../../results/curvature/endpoints_by_start.csv) | Step 100 only. Choose the lower immediate loss of the two signs, then compare at step 20,000. First hit of MSE below 0.01 since the checkpoint is −1 if absent. |
| [independent.py](../../src/curvature/independent.py) | [both_signs.csv](../../results/curvature/both_signs.csv) | Independent backpropagation implementation with complex-step differentiation. Checks original and selected outcomes and evaluates the other sign. |
| [audit_checks.py](../../src/curvature/audit_checks.py) | [checks.txt](../../results/curvature/checks.txt) | Cross-checks flips, overlap of rescued starts and the output Jacobian rank. |
| [response.py](../../src/curvature/response.py) | [response.csv](../../results/curvature/response.csv) | Retrospective first and second parameter variations. Validated against symmetric finite differences at radius 0.001. |
| [witness.py](../../src/curvature/witness.py) | [witness.txt](../../results/curvature/witness.txt) | Constructed two-parameter sigmoid regression with soft labels. Uses 90-digit arithmetic and checks baseline observations and perturbed loss differences. |

The four direction names are lowest (most negative eigenvector), second (second-smallest eigenvector), random (one independent unit direction per start, shared across radii), and gradient (normalized gradient). Eigenvectors have arbitrary signs. Either compare opposite signs symmetrically or use the sign with lower immediate loss. A count marked greedy uses the latter. The symmetric counts use the average loss across the two signs before comparing with the unchanged run. A difference within 10⁻¹² in absolute MSE is neutral in the intermediate sign counts. The columns ending in _001 use a threshold of 0.001. Positive loss differences are harmful. The final success cutoff is applied directly to each final loss without a tolerance.

All methods use full-batch gradient descent with learning rate 1 in the archived pilot. Wall-clock diagnostic costs are not included in the step comparison. Simulated modified branches never enter the reference labels. The numerical analysis was rerun in a separate directory, and all generated CSV and text files matched byte for byte in the tested environment.
