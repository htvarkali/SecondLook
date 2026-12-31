# Using cached errors as predictions

[Wang et al., BranchCert](https://arxiv.org/abs/2611.41181) reuse earlier scores by testing residuals under sampling without replacement. [Hsu and Shekhar](https://arxiv.org/abs/2607.17409) study sequential model evaluation. The [comparator](bet.py) adapts residual betting to a one-sided checkpoint test. Its own fixed mixture and stage search are specified below. We make no claim to exactly reproduce either paper's implementation or guarantees.

## Risk on a passing checkpoint

Freeze a panel of N binary errors and a prediction q for each item, obtained by averaging one or two earlier error vectors. The order is a new uniform permutation independent of these fixed inputs. The auxiliary vector can be inaccurate. For an allowed error count E, a passing checkpoint has total residual at most E minus the sum of predictions. After i observations, write m=N−i and R for this upper bound less the sum of residuals already seen. The next residual r is in [−1,1] with conditional mean at most μ=R/m.

For −1<μ<1, update each wealth process by the factor

$$
1+\lambda\frac{r-\mu}{1+\mu}.
$$

The seven values of λ are 0.015, 0.03, 0.06, 0.12, 0.24, 0.48 and 0.80. Each factor is nonnegative and has conditional expectation at most one. Use a unit factor if μ≥1. If μ=−1 the only passing possibility is r=−1, also assigned a unit factor. A path with μ<−1 or μ=−1 and r>−1 contradicts passing and can reject directly.

Average the seven products, each starting at one. On passing patterns this is a nonnegative supermartingale. By the maximal inequality the probability of ever crossing 100 is at most 1%. A scheduled read tests only its final value. This protects the first scheduled hit on a passive trajectory independent of the new permutation. It gives no simultaneous guarantee across starts sharing an order.

The code forms the normalized increment as (mr−R)/(m+R), accumulates logarithms in float64 and caps each exponent at 500 before taking the mixture. Clipping reported values can only reduce them in exact arithmetic. Impossible paths are flagged with a large finite value. The implemented cutoff of 100.000001 allows numerical slack. The [small tests](test_bet.py) compare every permutation of passing four-item patterns against exact rational products. They provide no general machine-precision proof.

## Cost selection

Use 32 paired PCG64 permutations and test every choice of one, two or three lengths among the eleven interior multiples of 1,024. The e-value requires no split of the risk across these looks. Optimize mean development chunk cost with earlier lengths breaking ties after fewer reads. A rejection on a passing development check is billed immediate completion of the suffix. The forecast includes incremental forward prices and omits the cost of computing the mixture, packing, and any delay after a missed hit. The running implementation pays for prefix computation at every actual read. Full validation remains mandatory before claiming success.
