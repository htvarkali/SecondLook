# How much validation work could an ideal screen remove?

This exploratory diagnostic concerns **expected images**, conditional on a fixed path of order-invariant predictions. It has no effect on the timing decision. It uses only the full checks of the original late control (tail), including unsuccessful starts.

## Admissible rules

Let the full panel have size $N=6000$ and the target be $T$. The screen may reject a checkpoint at $n=0,512,1024,\ldots,5632$ observations. A hit requires a full check. Within each checkpoint the screen may inspect any part of the ordered **correctness bits** seen so far and use independent coins. Its rule may vary by step but uses no earlier checkpoints' observations, identities, training signals or logits. Require probability of premature rejection at most $\alpha=0.01$ for **each** full count $K\ge T$. Size at $T$ alone suffices for the calculations at $K<T$. The extra requirement ensures the hit allowance even for nonmonotone rules.

Take expectation over a uniform permutation independent of the prediction path. Reusing that permutation is allowed. Every failure through the first true late-grid hit or horizon must be reached, since full verification is mandatory and the screen only affects monitoring. A first hit is also reached. Its expected saving is at most $\alpha N$, and ignoring costs after a missed hit can only increase the estimated savings. No independence across checkpoints is needed.

## A prefix envelope

Write $p_K^n(x)$ for the hypergeometric probability of $x$ correct in the first $n$ draws from $K$ correct among $N$. For fixed $K<T$, the ratio $p_K^n(x)/p_T^n(x)$ decreases on common support. Its ratio at consecutive counts is

$$
\frac{K-x}{T-x}\frac{N-T-n+x+1}{N-K-n+x+1}\le1.
$$

Any alternative-only mass lies below the null support. Given the count, all strings are equiprobable under either law. The event “already rejected by $n$” is therefore a randomized count test of size at most $\alpha$, even for a path-dependent rule within this checkpoint. By the Neyman–Pearson argument its power is bounded by

$$
B_n=\Pr_K(X_n<j)+r p_K^n(j),\quad
j=\min\{x:\Pr_T(X_n\le x)\ge\alpha\},\quad
r=\frac{\alpha-\Pr_T(X_n<j)}{p_T^n(j)}.
$$

Each batch of width $w_n=\min(512,N-n)$ is saved exactly when rejection has occurred by $n$. Thus the expected number of images saved at this check is at most $\sum_n w_n B_n$. This relaxed envelope allows incompatible rejection events at successive prefixes.

## Enforcing nested decisions

For any $\lambda\ge0$, subtract $\lambda$ times the probability of ever rejecting early under $T$ from the expected images saved under $K$. Optimize this penalized quantity and add back $\lambda\alpha$ to upper-bound the feasible saving. A backward recurrence computes the optimum. Set $V_N=0$, let $m=n+w_n$ and use

$$
V_n(x)=\max\left\{ (N-n)p_K^n(x)-\lambda p_T^n(x),\quad
\sum_y H_{n,m}(x\mid y)V_m(y)\right\},
\qquad H_{n,m}(x\mid y)=\frac{\binom n x\binom{m-n}{y-x}}{\binom m y}.
$$

Here $V_n(x)$ sums unnormalized optimal continuation values over all length-$n$ strings with count $x$, treating each as reached. All such strings have the same two likelihoods and the same continuation options. For the wait action, the fraction of strings with count $y$ at $m$ that descend from this group is exactly $H_{n,m}$. This proves the recurrence by backward induction, including states impossible under one population. Randomization cannot increase a linear penalized optimum.

The code uses $\lambda=\sum_n w_n s_n$, where $s_n=p_K^n(j)/p_T^n(j)$ at that prefix's boundary. Then $V_0(0)+\lambda\alpha$ cannot exceed the prefix envelope. For each rule, replacing the ever-rejection penalty with $\sum_n w_n s_n\Pr_T(\text{rejected by }n)$ weakens the penalty. Optimizing each resulting prefix term independently and adding $\lambda\alpha$ yields exactly $\sum_n w_n B_n$ by thresholding each likelihood ratio at $s_n$. This particular dual choice requires no optimization loop. It need not be the tightest bound.

## Reporting

Sum the bounds for all $K<T$ and add $\alpha N$ per qualifying check. Divide by $N$ times the number of tail checks, then multiply by 100. The fitted single look at prefix $b$ with cutoff $c$ has analytical expected gross saving $(N-b)\Pr_K(X_b\le c)$ per check through the first hit. Report its failure-only contribution separately. Both calculations ignore all additional checks following a missed hit. The implementation evaluates the formulas with floating-point probabilities, without certified rounding.

From the repository root after the standard audit, run

```sh
PYTHONPATH=late python -B late/ceiling.py late/results/attempts.jsonl late/calibration/policy.json
```

A ceiling on expected validation images gives no ceiling on observed wall time. Training, setup, synchronization, recovery and nonlinear batch costs all matter. Changing the schedule, carrying state across checks or using additional information changes the decision class. This argument makes no priority claim.
