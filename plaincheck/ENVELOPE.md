# An oracle bound for a single uniform prefix

[Computed ceilings](ORACLE.md) · [Calculation](oracle.py) · [Independent small cases](test_oracle.py) · [Price measurements](grid_probe.json) · [Measurement code](grid_probe.py)

**Question.** Could a better choice of one read length alone deliver a 5% reduction on the measured plain CNN trajectories? The evidence here is a conditional, post hoc cost calculation. The oracle sees more than any deployable policy. Its prices are measured separately. The answer depends on the definition of the policy class and the treatment of missed hits.

## Fix the estimand

Take the full sequence of checks up to the first qualifying check or the horizon from the [packed full receipts](results/attempts.jsonl). Freeze the vector of correctness bits at each step. Use the packed wall time W as the scale, leaving training unchanged. In this calculation **force completion on true hits**, even if a screen would have missed the hit. We compare the expected cost of checks on these fixed paths. Every failed check remains on the path. No realized path is selected for having made zero mistakes.

This is a diagnostic for a fixed reference schedule. It does not bound ordinary expected time when missed successes can change stopping, even with a small probability. For example, on a path containing a single pass, a rule that randomly rejects with probability 1% could have a lower expected check cost and a worse success rate. Conditioning after the fact on no misses can also select earlier decisions when later actions use the past.

## Bound the probability of early exit

Let N = 6,000 and T be the target. At a check with K correct answers, grant the oracle a choice of full validation or a single prefix of length n in {512, 1,024, …, 5,632}. The action can depend on the past and even on the latent K. After selection require a fresh simple random sample without replacement, uniform conditional on the full path, history and action. Allow randomized rejection based on the prefix count. Every candidate decision rule must satisfy the 1% constraint at K = T for every past and length **even if the oracle would never choose that action at a hit**. The test cannot use the hidden K. The oracle may choose only among individually valid tests.

Write p_K(x) for the hypergeometric count mass. For K < T, the ratio p_K(x)/p_T(x) decreases with x on the common support. The ratio of successive ratios is

$$\frac{K-x}{T-x}\frac{N-T-n+x+1}{N-K-n+x+1}\leq 1.$$

Lower-only support points can always be rejected at zero null cost. Upper-only points give no additional power. For a fixed null budget, moving rejection mass to a smaller count with larger likelihood ratio cannot decrease power. Therefore the optimal rule fills the lowest counts first. It is the same rule for every K < T. Monotonicity under addition of correct labels gives validity for the entire composite null.

Let b be the first count where the null CDF exceeds 0.01. Reject below b and at b with probability

$$q=\frac{0.01-\Pr_T(X<b)}{p_T(b)}.$$

The code obtains b and q by integer placement counts and rational division. It evaluates the maximum rejection power P(K,n) = Pr_K(X < b) + q p_K(b) numerically. For K ≥ T the pricing calculation sets P to zero by forced completion.

**Check by hand.** For N = 20, T = 2 and n = 18, the first two masses are 1/190 and 36/190. The rule randomizes at one correct with q = 1/40. When K = 1 it rejects with probability 0.1 + 0.9/40 = 0.1225. The tests also solve finite linear programs over all rejection probabilities with a separate inequality for every null population. They check the 22 actual boundaries exactly.

## Bound the cost

Let F be the mean full cost. At length n let R be the price of early rejection and C the price of completing after that read. In this additive model each price is constant across steps at a given head width. Expected cost is C − p(C − R) with 0 ≤ p ≤ P. When rejecting is more expensive, grant p = 0. Thus a lower bound for each check is

$$B(K)=\min\left(F,\min_n\{C_n-P(K,n)\max(C_n-R_n,0)\}\right).$$

The inequality is conditional on the entire past and holds before the new draw. Taking expectations and summing over the fixed path gives the bound on the saving fraction

$$\frac{\sum_i [F-B(K_i)]}{W}.$$

This permits a different choice per checkpoint. It also gives a separate bound for each restricted menu containing full and just one length. The oracle may ignore all costs of obtaining its extra information.

## What the calculation can rule out

Under these prices even the oracle falls short on noisy CIFAR-100. The Tiny ceiling above 5% is a necessary opportunity, not evidence of an attainable gain. The real history screen changes sample selection, so this count-only theorem does not apply to that policy. It also excludes adaptive multiple reads, correlated reuse of a single order, policy mixtures that spend the error budget unequally across lengths, changes in training and different devices.

The [552 timing records](grid_probe.json) cover 23 modes per head width, 12 randomized blocks, one contiguous synthetic panel per width and a new measurement session. Each mode is warmed once. We priced no gather, policy selection, training overlap or counterfactual accuracy change. Repeating the calculation after omitting one timing block at a time checks price sensitivity only. It cannot establish invariance across hardware, clock drift or new image panels.

The ingredients are standard level-constrained testing and additive costing. This bound asks a different question from the [adaptive read separation](../readcost/SEPARATION.md) and gives no priority claim for threshold tests.
