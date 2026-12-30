# Theory checks for the single-checkpoint policy

The [manuscript section](../paper/theory.tex) contains the proofs. This note records the assumptions, a finite example that can be checked by enumeration, and the numerical checks on the Hessian.

## What the price measures

Fix an observed cheap signal, one optional diagnostic, and a continuation cutoff chosen before each independent run. Earlier successes incur no diagnostic charge. The extra diagnostic must not change the training trajectory.

The population price in the theorem compares the best rules measurable with respect to two information sets. It depends on conditional expectations of future cost **and** success. An AUC does not determine these expectations. A comparison of two fitted models does not in general estimate this optimal information value. A diagnostic such as an eigenvalue is redundant if the cheap signal already determines it. The relevant information sets are the summaries actually given to the decision rule.

For a *frozen* policy with total work $k$ before the extra charge, $s$ successes and $M$ purchases, its cost at price $h$ is $(k+hM)/s$. Against a comparator with fixed cost $r_0$ per solution, the empirical break-even price is $(r_0s-k)/M$. If this is negative, even free measurements cannot make the unchanged decisions competitive. With no successes the policy has infinite cost. With no purchases the cost is independent of price. Refitting or retuning at another price can change all three totals.

### Exact example

The following is a mathematical example, separate from the network data. Three equiprobable starts have first-hit times 200, 800 and infinity. At step 100 the cheap signal identifies whether each start would solve by 900. A paid measurement distinguishes the two successful starts. For any policy here, one can sum costs and successes across the three starts and divide.

| Policy | Costs, ordered by first-hit time | Successes | Work per solution |
|---|---|---:|---:|
| Cheap, cutoff 900 | 200, 800, 100 | 2 | 550 |
| Cheap, cutoff 200 | 200, 200, 100 | 1 | 500 |
| Measure all, keep only the fastest | $200+h$, $100+h$, $100+h$ | 1 | $400+3h$ |
| Measure only predicted successes, keep only the fastest | $200+h$, $100+h$, 100 | 1 | $400+2h$ |

At cutoff 900 the mandatory and selective break-even prices are 50 and 75. Allowing cutoff 200 lowers the mandatory price to $100/3$. In particular $h=40$ gives 520 per solution, which beats 550 and loses to 500.

At the retuned cheap optimum $r_*=500$, the rich conditional net benefits for the three starts are $(400,-100,-100)$ at cutoff 200 and $(400,-200,-800)$ at cutoff 900. Conditioning these on the cheap signal averages the first two entries of each triple. The expected positive part is $400/3$ at either cutoff with the rich information, versus 100 and $200/3$ respectively with the cheap signal. The difference of the maxima is $100/3$. Taking the largest of the two within-cutoff differences would give $200/3$, twice the correct price.

The tests enumerate every allowed deterministic action in the example. They also check the equality cases. No simulation or machine learning model is used in this calculation.

## What the zero-output Hessian says

Take all $2^d$ binary inputs, augment each by a 1 for the hidden bias, and use the logistic sigmoid in both layers. With *both* the output bias and all output weights zero, the prediction is $1/2$ for every example and the mean squared loss is $1/4$ for any binary labels. The output gradients may still be nonzero along this constant-loss set.

Let $B$ be the hidden-to-output mixed Hessian block from the manuscript. The column for each hidden unit has support in its own block, and the output-bias column vanishes. The full Hessian generically has inertia

$$
(n_-,n_0,n_+)=(m,md,m+1)
$$

for **every** $d\geq1$ and any fixed binary labeling. Only the genericity statement requires the full Boolean cube in this argument. The proof isolates the all-zero input by sending the hidden input weights to positive infinity at zero hidden bias. The resulting nonzero mixed coefficient shows that the rational numerator cannot vanish identically.

For exceptional parameters the negative count is exactly $k=\operatorname{rank}B$. The negative subspace constructed in the paper still has dimension $k$. The form on hidden-output pairs $(u,s)$ with $Bs=0$ is nonnegative and this space has codimension $k$. This supplies the matching upper bound. For example, on XOR with all hidden parameters zero, the residual sums against the constant and each input coordinate vanish. Then $k=0$.

### Perturbing an ideal point

Let $\lambda_1\leq\cdots\leq\lambda_p$ be the eigenvalues at a generic ideal point and let $\epsilon$ bound a symmetric perturbation in operator norm. The variational characterization of eigenvalues bounds each eigenvalue change by $\epsilon$, since every unit-vector quadratic form changes by at most that amount. When

$$
\epsilon < \min\{-\lambda_m,\lambda_{m+md+1}\},
$$

at least $m$ eigenvalues stay negative and at least $m+1$ stay positive. The $md$ formerly zero eigenvalues lie in $[-\epsilon,\epsilon]$ with no fixed sign from this argument. The bound explains why an exact negative count can be unstable. It supplies neither a uniform gap over hidden parameters nor a prediction about later training.

## Reproduction

Run from the repository root.

~~~sh
python3 src/plateau_check.py
python3 -m unittest discover -s tests -p 'test_theory*.py' -v
~~~

The [check script](../src/plateau_check.py) preserves the original seed 77 and the architecture order in the [network generator](../src/gen.py). It samples 500 parameter vectors uniformly on $[-1,1]$ for each architecture, sets the last $m+1$ coordinates to zero and classifies eigenvalues of magnitude at most $10^{-12}$ as numerical zeros. All 2,500 matched the predicted inertia. The tests independently construct every Hessian block for several dimensions and labelings, including constant labels, and check degenerate examples.

The [archived pilot](../data/codex_xor_200_seeds.csv) is a separate comparison. At step 100 only 47 of 200 actual 2-2-1 starts had exactly two negative eigenvalues at the same tolerance. The [counts](../results/plateau_check.csv) record both checks. No claims about trajectories, transfer, or the value of eigenvalue magnitudes follow from the idealized sign count alone.
