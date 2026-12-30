# A lower immediate loss can still lead to more XOR failures

This exploratory replay compares one perturbation with unchanged training on the same 200 previously examined starts. The main study asks whether to restart or continue under an equal compute budget. These perturbations answer a separate question. They omit the cost of measuring the Hessian and testing both signs, and there is no restart arm.

## Paired outcomes

The 2-2-1 sigmoid network starts with nine parameters sampled uniformly from [−1, 1]. Full-batch gradient descent minimizes mean squared error (MSE) at learning rate 1. At update 100, move the parameters by Euclidean distance 0.1 along a unit direction, choosing the sign with lower immediate MSE. A run succeeds if MSE is strictly below 0.01 after 20,000 total updates.

Both eigenvector choices [lowered immediate loss](../../results/curvature/paired_effects.csv) on all 200 starts. They led to different outcomes at the endpoint.

| Direction | Misses rescued | Successes lost | Final misses | Mean capped updates saved |
|---|---:|---:|---:|---:|
| Continue unchanged | 0 | 0 | 33 | 0 |
| Lowest eigenvalue | 5 | 0 | 28 | 566.8 |
| Second-lowest eigenvalue | 6 | 12 | 39 | −518.6 |
| Isotropic random | 4 | 6 | 35 | −223.7 |
| Gradient | 0 | 0 | 33 | 31.1 |

[Endpoint data](../../results/curvature/endpoints.csv) compare each start to its unperturbed trajectory. Saved updates measure the difference in time to first hit the target from the checkpoint onward, counting 20,000 as the hit step when no hit occurs. A second implementation with explicit backpropagation and complex-step Hessians checked all eight combinations of direction and radius on these same starts.

- **Magnitude.** At radius 0.01 the lowest direction rescued zero and spoiled one. The second rescued one and spoiled zero.
- **Sign.** At radius 0.1 the [opposite sign](../../results/curvature/both_signs.csv) of the lowest direction rescued nine and spoiled thirteen. A fair coin over the two signs would yield 32.5 expected misses.
- **Uncertainty.** Five rescues and zero losses give an [unadjusted two-sided paired sign test](../../results/curvature/checks.txt) of p = 0.0625. We inspected multiple arms. The two eigenvectors rescued disjoint groups, an event with probability 0.340 under independent uniform draws of five and six of the 33 baseline misses. These counts give little evidence of distinct failure mechanisms.

## Why the immediate effect can change

At step 100 both eigenvalues were negative on all starts. After 700 more updates the [curvature of future loss](../../results/curvature/response.csv) with respect to the initial displacement was positive in 107 of 200 starts for the lowest direction and 112 for the second. Keeping only the first derivative of the training trajectory gave the wrong sign in 30 and 40 cases, respectively. Including the second derivative yielded zero opposite signs against symmetric finite differences at radius 0.001. This retrospective calculation uses the future trajectory. It does not establish that we can predict the effect at the checkpoint.

The [derivations](THEORY.md) include a separate construction where two soft-label tasks have indistinguishable baseline measurements and opposite delayed responses. In the XOR replay every prediction Jacobian at step 100 had full row rank. Given the inputs, weights and complete gradient, the residual is therefore identifiable here. The construction alone cannot explain the XOR outcomes.

## Separate learning-rate check

In the [archived learning-rate sweep](../../results/curvature/learning_rates.csv), 10, 17 and 46 of 1,000 starts at initialization ranges ±1, ±2 and ±4 changed success status across fixed learning rates 0.5, 1, 2 and 5. The runs share starts across rates. This comparison applies to choosing a fixed rate from initialization and leaves mid-run changes untested.
