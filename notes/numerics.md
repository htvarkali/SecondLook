# Independent numerical audit of the first-hit study

**All 320 first-hit records agreed exactly**, including 54 starts without a hit by their deadline. The audit covered development rows 0–63 of each setting in the [study protocol](experiment-plan.md). The two implementations also agreed on which update first crossed the target for each of the 266 solves. This checks the numerical implementation on a fixed subset. It gives no estimate of a restart policy's benefit.

## First-hit paths

The [independent implementation](../src/check_paths.py) regenerates development starts from the specified seeds and checks their equality against the generator. It forms parity labels by multiplying signs, reverses the truth-table order, uses unclipped sigmoids, and evaluates a separate vectorized backward pass for the full mean squared error. At each update, including update zero, it records the first MSE strictly below 0.01. Terminal comparisons use weights at the first hit or the deadline for a miss.

| Setting | Deadline | Solves / 64 | Latest hit | Max parameter difference | Max terminal MSE difference |
|---|---:|---:|---:|---:|---:|
| XOR 2-2-1 | 20,000 | 55 | 5,871 | 1.13e−13 | 1.02e−15 |
| XOR 2-3-1 | 20,000 | 56 | 17,036 | 1.02e−13 | 9.35e−16 |
| XOR 2-4-1 | 20,000 | 52 | 17,197 | 9.15e−13 | 8.00e−15 |
| Parity 3-3-1 | 40,000 | 44 | 34,419 | 3.03e−13 | 3.13e−15 |
| Parity 3-4-1 | 40,000 | 59 | 19,515 | 2.74e−13 | 2.26e−15 |

The closest reference loss to 0.01 was 7.54e−9 away across 2,535,013 observations up to and including the first hit or deadline. The [C trainer](../src/first_hit.c) gave identical hit times and terminal parameters with one and four workers. For each setting's latest solve, stopping one update earlier produced a miss and stopping exactly there produced a hit. The saved solution passed at update zero. A [separate test](../tests/test_long_paths.py) supplies a target of exactly 0.25 to the C routine on zero weights. Equality fails and the next representable target above 0.25 succeeds.

## Derivatives and features

The reference uses imaginary perturbations of size 10⁻²⁰ in every coordinate. Differentiating its loss and gradient at updates 0, 100 and 1,000 checked the [analytic gradient and Hessian](../src/gen.py) on 960 parameter vectors. Maximum absolute discrepancies were 1.19e−16 and 2.01e−16 respectively. Reconstructing the history pairs, checkpoint weights, Hessian features, width feature and normalized transfer spectrum gave a maximum difference of 5.77e−11 across those feature arrays.

For Tangent, the reference propagates the complex perturbations through all 100 updates directly. This checks the full ordered Jacobian passed to the [diagnostic SVD](../src/trajectories.py), including multiplication order. Its maximum entrywise discrepancy was 4.57e−14.

**Tangent is sensitive to rounding.** On 90 of 320 starts at least one calculation had a smallest singular value below 10⁻¹² times the largest. The maximum absolute difference in the reported log singular values divided by 100 was 5.02e−4 overall and 7.32e−7 on the other 230 starts. Both methods floored the same number of singular values at 10⁻¹⁵ for each start. Agreement of the matrices does not guarantee stable logarithms near singularity. Tangent is a descriptive comparator and neither primary contrast uses it.

## Reproduce

Run from the repository root with the project dependencies and a C99 compiler. The audit used Python 3.12.4, NumPy 2.6.0, Apple Clang 21.0.0 and arm64 macOS. Small rounding differences are platform dependent. The long check regenerates only development starts and reads no result files.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_long_paths.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B src/check_paths.py
```
