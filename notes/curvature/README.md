# Reproducing the XOR perturbation pilot

Read the [findings and limitations](RESEARCH.md) and [derivations](THEORY.md). This exploratory replay uses the [archived inputs](../../data) and [network implementation](../../src/gen.py). It runs offline after installation.

From the repository root in a Python 3.12 environment, run

```sh
python3 -m pip install -r requirements.txt
python3 -B src/curvature/reproduce.py
python3 -B -m unittest discover -s tests -p 'test_intervention.py' -v
```

The replay overwrites the nine files in [results/curvature](../../results/curvature). Floating-point rounding may vary across platforms. Keep Python assertions enabled.

| Script | Output and checks |
|---|---|
| [check_pilot.py](../../src/curvature/check_pilot.py) | [Learning rates](../../results/curvature/learning_rates.csv), [paired effects](../../results/curvature/paired_effects.csv) and [per-start losses](../../results/curvature/per_start.csv) at steps 100 and 300 for three perturbation radii. Horizon counts subsequent updates. |
| [endpoint.py](../../src/curvature/endpoint.py) | [Summary](../../results/curvature/endpoints.csv) and [per-start endpoints](../../results/curvature/endpoints_by_start.csv) for two radii at step 100. A hit step of −1 means there was no hit from the checkpoint through step 20,000. |
| [independent.py](../../src/curvature/independent.py) | [Both signs](../../results/curvature/both_signs.csv). Checks immediate losses for each sign and final losses for the chosen sign and baseline with a second implementation. |
| [audit_checks.py](../../src/curvature/audit_checks.py) | [Counts, overlap, paired sign test and Jacobian rank](../../results/curvature/checks.txt). |
| [response.py](../../src/curvature/response.py) | [Future curvature](../../results/curvature/response.csv) using trajectory derivatives and symmetric finite differences at radius 0.001. |
| [witness.py](../../src/curvature/witness.py) | [Separate soft-label example](../../results/curvature/witness.txt) evaluated at 90-digit working precision. |

## Reading the columns

The four directions are the two eigenvectors with smallest algebraic eigenvalues, one isotropic unit vector per start and checkpoint shared across radii, and the normalized gradient. For reproducible `plus` and `minus` labels, [directions.py](../../src/curvature/directions.py) makes the largest-magnitude component of each eigenvector positive, breaking exact ties by the first index. It rejects a gap between consecutive eigenvalues among the lowest three at or below 10⁻¹² times the larger of 1 and the spectral radius. Sign normalization cannot resolve a repeated eigenspace.

The symmetric effect averages both losses before subtracting the unchanged loss. Positive values indicate harm. Greedy counts use the sign with lower immediate loss, choosing plus in a tie. A change within 10⁻¹² in absolute MSE counts as neutral for intermediate comparisons. Columns ending in `_001` use 0.001. Final success requires MSE strictly below 0.01.
