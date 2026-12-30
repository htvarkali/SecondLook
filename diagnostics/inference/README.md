# Can any paid checkpoint save 15%?

A negative answer could save the cost of fitting a new diagnostic. This screen uses **completed** training paths and a frozen reference. It tests whether even knowing the future at a specified checkpoint could yield the proposed saving. An inconclusive result says nothing about whether an implementable predictor exists.

**Evidence status.** The [image replay](retrospective.csv) is exploratory. Its outcomes were known before the test was designed. The [validation study](validation.csv) uses artificial laws with known truth. Neither supplies a fresh population test on image data. The results below leave the [original protocol](../../extensions/PROTOCOL.md) unchanged.

## Population and decision class

Fix the training law, target, measurement grid, reference policy and sample size in advance. Draw independent, identically distributed runs within a setting, conditional on the frozen design. Observe $(T,C,S)$ on each run. The first hit $T$ belongs to $0,5,\ldots,D$ with $D=80$, or is infinite for a miss. The unpaid reference stops at the first hit or its own limit $L\in\{10,15,\ldots,80\}$. Thus $C=\min(T,L)$ and $S=1\{T\le L\}$. The reference may warn at 10. Dependence between its action and the future is allowed. Record the entire path to the first hit or deadline even if the reference would abandon it.

Assume $\mathbb E C>0$ and $\mathbb E S>0$. The expected work through the first successful restart is $R=\mathbb E C/\mathbb E S$, by conditioning on the first attempt and restarting independently after failure. The alternative policy class counts hits through $t$ first, charges every survivor $h\ge0$ and allows a single abandonment decision at $0<t<D$. A retained start follows its unchanged trajectory. Give the decision maker perfect knowledge of $T$. This covers all same-price single-checkpoint predictors, including randomized ones and shorter continuation cutoffs, by domination. It excludes selective purchase, altered learning dynamics, new targets, repeated decisions, extra deadlines beyond $D$ and wall-clock effects.

**Feasibility null.** For $0<\rho\le1$, some such oracle with positive success probability has work per success at most $\rho R$. Our example uses $\rho=17/20$, $t=10$ and $h=4$ updates. The test aims to rule out feasibility. It does not test the achieved performance of a particular learned policy.

## Theorem 1 · A computable finite-sample exclusion test

Fix a test level $0<\alpha<1$. For $0\le u\le1$ let $w=(1-u)/D$ and define

$$
X(u)=w[\min(T,t)+h\,1\{T>t\}]
 -1\{T\le D\}[\rho u-w(T-t)_+]_+,\qquad
Y(u)=uS-wC .
$$

The entire second term of $X$ is zero for a miss, including at $u=1$. The code uses 85 only as a category. For $u_*=R/(D+R)$ we have $\mathbb E Y(u_*)=0$. Feasibility is **equivalent** to $\mathbb E X(u_*)\le0$.

*Proof of equivalence.* Subtract credit $\rho R$ for each success from the work on a start. Count early hits immediately. For a survivor, pay the base including the fee, then keep precisely future hits with delay below the credit. Either choice is optimal at equality. A miss cannot earn credit. This attainable pathwise minimum is $(D+R)X(u_*)$. The assumption $\mathbb E C>0$ implies $\Pr(T>0)>0$, so the expected base is positive for $t>0$. A rule with no successes therefore cannot attain a nonpositive expected residual. Dividing by its positive success probability proves the equivalence.

Choose a deterministic finite partition of $[0,1]$ into closed intervals with disjoint interiors and a fixed list of $K$ pairs $(\theta,a)$ with $0\le\theta\le1$ and $0<a<1$. On each interval $I$ with endpoints $\partial I$, put

$$
Z_\theta=(1-\theta)X+\theta Y,\quad
b_{I,\theta}=\max\left(10^{-5},\max_{v\in\partial I,\ o\in\mathcal O}[-Z_\theta(v;o)]\right),
\qquad
W_{Ik}(v)=\prod_{i=1}^n\left[1+\frac{a_k Z_{\theta_k}(v;o_i)}{b_{I,\theta_k}}\right].
$$

The known support $\mathcal O$ pairs **every** possible $T$ with every reference limit $L$, respecting the hit-first convention, including states missing from the sample. The statistic

$$
E_n=\min_I\frac1K\sum_{k=1}^K \min_{v\in\partial I} W_{Ik}(v)
$$

is nonnegative with $\mathbb E E_n\le1$ under feasibility. Reject at $E_n\ge1/\alpha$.

*Proof.* $X$ is affine minus a positive part of an affine function for each finite hit, and affine on misses. Hence $Z$ is concave. Its minimum over each interval occurs at an endpoint, so all factors are at least $1-a_k>0$. Log wealth is concave by composition with increasing concave log and addition. Each component's endpoint minimum therefore bounds its wealth below throughout the interval. Fix one interval containing the population witness $u_*$. At this witness, each factor has mean at most one under feasibility. Independence gives the same for its product. The statistic is bounded by the mean of these products at the witness. Take expectations and apply Markov's inequality. The componentwise minima **precede** averaging because the mixture need not be log-concave. No plug-in estimate of $R$ enters the proof.

**Several options and settings.** For a prespecified finite menu of single common checkpoints, the minimum of their statistics tests whether any choice works within a setting. The checkpoint cannot be chosen differently for each observed path. Across eight settings let $G$ be the arithmetic mean of the six smallest e-values. If at least six are feasible, fix any six true nulls. On every sample $G$ is bounded by their mean, so $\mathbb E G\le1$ with arbitrary cross-setting dependence. A rejection concerns the count alone. It does not identify individual failures or test all criteria of the original image report. Choosing a favorable menu, price, test variant or sample size after inspection voids this fixed-design argument.

## Theorem 2 · A failure of the fixed grid and a consistent repair

For a fixed partition and bets, define the population rate

$$
g=\min_I\max_k\min_{v\in\partial I}\mathbb E\log W_{Ik}^{(1)}(v),
$$

where the superscript denotes one factor. Then $\log E_n/n\to g$ almost surely. Indeed, replacing each mean of exponentials by its largest component changes the log by at most $\log K$. Apply the strong law to finitely many bounded endpoint logs. This also gives a finite-sample power certificate. For each of $m$ intervals fix a maximizing bet and let $B>0$ bound the range of each selected endpoint log over the support. For $\epsilon>0$,

$$
\Pr\{\log E_n<n(g-\epsilon)-\log K\}\le 2m\exp(-2n\epsilon^2/B^2).
$$

Apply [Hoeffding's inequality](https://doi.org/10.1080/01621459.1963.10500830) to the two endpoints of each selected bet and take a union bound. Thus when $g>0$, a sufficient sample size for power at least $1-\beta$ is the larger of $2\log(K/\alpha)/g$ and $2 B^2\log(2m/\beta)/g^2$, rounded up. This is a law-dependent planning bound, potentially loose. It applies to fixed grids and fixed bets. It cannot be estimated on the same outcomes and treated as a guarantee.

**Counterexample.** The fixed pilot uses $m=128$ equal intervals, directions $j/32$ for $j=0,\ldots,32$ and stakes $0.05,0.15,0.35,0.60,0.85,0.97$, all combinations equally weighted. Let $(T,C,S)$ be $(20,20,1)$ with probability $p$ and $(\infty,80,0)$ otherwise. The ratio of optimal to reference work per hit is $(14+10p)/(80-60p)$. At $p=54/61$ this is exactly $17/20$, with $u_*=41/149$. Both moments have mean zero there. On a miss the projected numerator is proportional to $14(1-\theta)-80\theta$, zero only at $7/47$. Every pilot direction misses that hedge. All its factors therefore have mean one and are nonconstant at the witness. Strict Jensen makes every expected log negative. By concavity the smaller endpoint expectation on the witness interval is negative for each bet. Thus $g<0$. Continuity in $p$ gives **strictly infeasible** laws just above $54/61$ where the statistic still tends to zero almost surely.

**Refinement.** For each fixed, prespecified $n$, use $m_n=8\lceil\sqrt n\rceil$ equal intervals and append the stake $a_n=1/(8\lceil n^{1/4}\rceil)$ to all directions. Theorem 1 still holds. For every fixed strict alternative the refined statistic diverges almost surely.

*Proof.* At $u\le u_*$ the nonincreasing function $\mathbb E X(u)$ is strictly positive. For $u>u_*$, $\mathbb E Y(u)>0$. By compactness their pointwise maximum has positive minimum $\delta$. Uniform continuity makes one coordinate have expectation at least $\delta/2$ at both endpoints of each sufficiently short interval. Because the support is finite, convergence of empirical frequencies gives uniform convergence of both sample means over all $u$. Eventually the selected coordinate has empirical mean at least $\delta/4$ at both endpoints, almost surely. Normalizers are bounded above by a constant $M$ and below by $10^{-5}$, so normalized projections are uniformly bounded by a constant $H$ in magnitude. For the selected axis and shrinking stake, $\log(1+x)\ge x-x^2$ for $|x|\le1/2$ gives

$$
\log E_n\ge n\left(a_n\delta/(4M)-a_n^2 H^2\right)-\log(33\cdot7)\longrightarrow+\infty .
$$

This is pointwise consistency. There is no uniform power guarantee near the boundary, no monotone gain over the pilot and no permission to stop opportunistically. The proof needs the two axes. Intermediate directions can improve finite-sample power.

## Synthetic experiments

[Validation code](validate.py) evaluates single-setting tests at $\alpha=0.05$, $n=64,256,512$. Each row reports the probability of **excluding** feasibility. This is a false exclusion when the population ratio is at most 0.85, otherwise power. Population truth comes from enumerating all possible hit thresholds with rational costs. The same samples feed each method. All rows, including failures, are in [validation.csv](validation.csv).

* **Binary laws.** In the counterexample vary $p$ over $0.02,54/61,0.90,0.95,0.99$. Enumerate all $n+1$ possible counts and sum exact integer binomial masses for the computed rejection sets. No random seeds are involved. When the two possible outcomes are known in advance, the null reduces to $p\le54/61$. The restricted binomial test uses the largest upper tail with boundary probability at most 0.05. The same count also gives a valid test on unrestricted logs, as shown after the table.
* **Mixed laws.** Fix hits at 5, 55 and 70 with probabilities 0.10, 0.30 and 0.35, and misses with probability 0.25. The baseline retains all hits. It warns at 10 on none, 12/25 or all misses, otherwise charging 80 for a miss. Use 1,024 multinomial samples per law and size, NumPy PCG64 seed $720041+10n+j$ for $j=0,1,2$ in that order. The maximum Monte Carlo standard error of each proportion is 0.015625. A simulated zero does not imply zero risk.
* **Ablations.** Compare the refined test with the fixed pilot, then remove intermediate directions or replace the pilot loss bound with the worst Cartesian combination of the two marginal minima. This last change leaves the observed sample paired. The larger loss bound weakly reduces bet sizes and can help when the fixed bets are too aggressive.
* **Hoeffding comparator.** Put $\eta=\sqrt{\log(2/\alpha)/(2n)}$. Unless $\bar S>\eta$, abstain. Otherwise set $U=(\bar C+D\eta)/(\bar S-\eta)$. Write $f_i(r)$ for the minimum work-minus-credit at credit $\rho r$. Reject if $\bar f(U)>\eta(t+h+\rho U)$. At the true $R$, the means of $RS-C$ and $f(R)$ are nonpositive under feasibility and their ranges have widths at most $R+D$ and $t+h+\rho R$. Except on a union of probability at most $\alpha$, the two sample means are at most $\eta$ times these widths. The first implies $U\ge R$. Since $\bar f$ is nonincreasing, the second then precludes rejection. This comparator is conservative.

| Law | $n$ | True ratio | Refined | Fixed pilot | Axes only | Cartesian | Hoeffding | Restricted binomial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Boundary | 256 | 0.850 | 0.000762 | 0.000762 | 0.00000448 | 0.000762 | 0 | 0.0358 |
| Near | 256 | 0.885 | 0.00681 | 0.00681 | 0.0000817 | 0.00681 | 0 | 0.143 |
| Separated | 64 | 1.022 | 0.0375 | 0.164 | 0 | 0.0375 | 0 | 0.373 |
| Separated | 256 | 1.022 | 0.699 | 0.699 | 0.173 | 0.699 | 0 | 0.981 |
| Mixed, warns on some misses | 512 | 0.896 | 0.0859 | 0.0908 | 0 | 0.134 | 0 | — |
| Mixed, warns on all misses | 64 | 1.082 | 0.753 | 0.782 | 0 | 0.0879 | 0 | — |

The 256-start screen frequently misses a modest shortfall. In the separated binary law it detects about seven in ten shortfalls, versus almost ten in ten for the restricted benchmark. No tested variant dominates. These simulations check selected laws. The proof supplies size control. No synthetic result demonstrates savings on trained networks.

### The same count without the binary restriction

This corrects an earlier statement that the restricted binomial test cannot apply to unrestricted logs. Let $A=\{T\in\{20,25\},\ S=1\}$, a reference success first hitting at update 20 or 25, and let $p=\Pr(A)$. For this section take $t=10$, $h=4$ and $\rho=17/20$. **Every feasible law on the full support has $p\le54/61$, and no smaller bound holds.**

*Proof.* Put $q=0.85R$. The least work minus credit on a path is $f(T)=\min(10,T-q)+4\,1\{T>10\}$, with $f(\infty)=14$. Theorem 1 shows that feasibility requires $\mathbb E f(T)\le0$. Suppose $p\ge54/61$. Paths in $A$ cost 20 or 25 and solve, and no attempt costs more than 80. Hence $20p\le R\le25+80(1-p)/p$, so $15<q<31$. Define $B=f(T)-0.85C+qS$. Since $\mathbb E B=\mathbb E f(T)$, it suffices to bound $B$ on each path.

* On $A$ we have $C=T$, $S=1$ and $f=T-q+4$. Thus $B=4+0.15T\ge7$.
* For a hit by update 10, $C=T$ and $S=1$, so $B=0.15T\ge0$.
* For a miss, or a later hit with $T-q\ge10$, $f=14$. Since $C\le80$, $B\ge14-68=-54$.
* For any other later hit, $f=T-q+4$. Since $C\le T$ and $S\ge0$, $B\ge4+0.15T-q>-27$.

Therefore $\mathbb E f(T)\ge7p-54(1-p)=61p-54$, which is positive when $p>54/61$. For sharpness let $(T,C,S)$ be $(20,20,1)$ with probability $54/61$ and $(\infty,80,0)$ otherwise. This is the boundary law above, with ratio exactly 0.85. $\square$

**The test.** Fix the event and $n$ in advance. Count how many of the $n$ independent starts fall in $A$. Under feasibility the count is binomial with success probability at most $54/61$. Rejecting on the largest upper tail that has probability at most $\alpha$ at $54/61$ therefore controls false exclusion. The same bound and test hold for the smaller event of a success first hitting at 20 alone, since the law used for sharpness lies in it. On the binary laws both counts equal the restricted benchmark's count, so its column gives their rejection probabilities. In the separated law at 256 starts these are 0.981151 for the count and 0.698531 for the refined test.

**Limits.** This competitor covers one setting, one checkpoint, this fee and this threshold. It discards everything outside its event. In the three mixed laws the event never occurs, so the test never rejects, including where the refined test often does. It does not replace Theorem 1 or give general consistency. We identified the event after the synthetic results were known. Choosing an event from the outcomes being scored would require valid selection control. These are synthetic power comparisons only. They change neither the [protocol](../PROTOCOL.md), the scoring code nor any decision on evaluation data, and no count was applied to such data.

## Reproduction and numerical audit

Run from the repository root with Python 3.12 and NumPy 2.6.0. The following commands run synthetic tests, emit synthetic validation CSV, and separately reproduce the archived pilot.

~~~sh
python -m unittest discover -s diagnostics/inference -v
python -m diagnostics.inference.validate
python -m diagnostics.inference.pilot
~~~

[The pilot](pilot.py) accepts a frequency mapping from $(T,C,S)$ to positive integer counts. `score(group)` and `refined_score(group)` return **natural log** e-values. The simulation uses floating-point log sums, halting if a betting score is within $10^{-10}$ of the decision threshold in log units. The guard is a diagnostic. It does not certify floating-point precision.

[The integer audit](certify.py) computes a conservative rational **raw** value. For the refined paired test use `lower_bound(group, refined=True)`. At $n=256$ there are 128 intervals, 33 directions and seven stakes including $1/32$. For the original grid use `refined=False`. Supported prices are zero and four, with $\rho=17/20$. The code scales $Z$ by $20Dm\cdot32$, represents its normalizer and all factors as integer ratios, then rounds each component minimum down to a multiple of $2^{-40}$. Averaging and taking minima preserve the absolute error bound of less than $2^{-40}$. The empirical ratio only orders the computations. The remaining bets in an interval can be skipped once its nonnegative partial sum cannot improve the smallest complete sum. For a prespecified six-of-eight decision compare the sum of the six smallest rational outputs divided by six directly to 20. This conservative rounding can only withhold a rejection.

**Archived illustration.** The loader checks the SHA-256 of the released [decisions](../../extensions/results/wave-0/decisions.csv), then takes only ordinary TimeCheap rows with forest seed zero, 256 distinct starts per cell. With the original fixed grid, the [log aggregates](retrospective.csv) are −1.002489 for free information, 7.169360 for a four-update fee, 0.327968 with paid axes alone, 5.400436 with Cartesian support and 3.272265 allowing any one paid checkpoint from 5, 10 or 15 in each setting. All use the same reference acting at 10. These descriptive scores depend on post hoc choices. They provide neither effect sizes nor a fresh rejection.

## Precedents and remaining scope

The restart ratio and net reward formulation follow [Streeter, Theorem 1 and §3.4](https://arxiv.org/pdf/1902.08285). The corresponding positive-part and sorted finite-scenario objectives have direct precedents in [Gergatsouli and Tzamos, Eqs. (1) and (3)](https://papers.nips.cc/paper_files/paper/2023/file/29d319f7c1513c9ecd81d3a6e9632a6e-Paper-Conference.pdf). Setting the opening cost to expected checkpoint work plus fees and assigning values of zero for early hits, remaining delay for later hits and infinity for misses recovers the positive-part equation.

The proof builds on [Waudby-Smith and Ramdas on bounded means](https://arxiv.org/abs/2010.09686), [Ryu and Wornell on vector observations](https://proceedings.mlr.press/v235/ryu24a.html) and [Vovk and Wang on e-value averaging](https://arxiv.org/abs/1912.06116). The six-smallest merger is exactly the lower trimmed mean in [Alnaji, §7.4, Eq. (20)](https://www.mdpi.com/2227-7390/14/21/3933) with $\lambda=1$ and subset size six. The proposed specialization pairs the unknown reference price with the oracle residual, covers the continuous nuisance interval by endpoint minima, and diagnoses and repairs a fixed-grid consistency failure. We make no priority claim. Comparison to stronger general-purpose tests and a prospective evaluation remain necessary.
