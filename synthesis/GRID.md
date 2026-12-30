# Which full checks should a schedule keep?

Predict the time of the first passing validation check. Run a full check at each time in the prediction set until success or the horizon. A time that is cheap to omit in terms of miss risk can be worth little if very few starts ever reach it. The relevant price for a failed check depends on the probability of a **later** first hit, including no hit.

Fix the panel, target, training procedure and grid $1,\ldots,d$. Let $Y$ be the reference first hit, with $Y=\infty$ for no hit through $d$. Monitoring must leave training unchanged until a verified pass stops it. Include $\infty$ in every prediction set at no cost. Missing a finite first hit counts even if a later full check succeeds. No persistence of a passing result is assumed.

## Exact risk for one new start

Let $n=m+1$ reference labels be exchangeable. Write $C$ for the histogram of $m$ fully monitored calibration starts and $Y$ for the new label. Draw a schedule from $C$ with independent external randomness. Write $p_j(C)$ for the probability of omitting finite time $j$. The omissions may be dependent. Let $e_j$ add one observation at label $j$. For the combined histogram $H=C+e_Y$ with counts $h_j$, put

$$
H_{\rm hit}=\sum_{j=1}^d h_j,\qquad
L(H)=\sum_{j\le d,\ h_j>0}h_j p_j(H-e_j).
$$

**Criterion.** At level $0\le\alpha\le1$, the following are necessary and sufficient for the respective guarantees under **every** finite exchangeable law.

| Miss probability to control | Required at every size-$n$ histogram |
|---|---|
| Over all starts | $L(H)\le\alpha n$ |
| Among starts with a finite reference hit | $L(H)\le\alpha H_{\rm hit}$ |

**Proof.** Given $H$, the new label is $j$ with probability $h_j/n$. Its removal leaves $H-e_j$. Earlier checks cannot certify a pass, so a miss occurs exactly when that finite label is omitted. The miss probability is $L(H)/n$, or $L(H)/H_{\rm hit}$ given a hit when $H_{\rm hit}>0$. Averaging gives sufficiency. A uniform permutation of any offending histogram proves necessity. This specializes the [augmented sample criterion of Bai and Ramdas, Lemma 3.1](https://arxiv.org/pdf/2610.35821#page=9). The [earlier rank rule](../trial/RANK.md) restricts the information used from $C$.

The second guarantee implies the first. For $n=100$, $\alpha=0.01$, a uniformly permuted sample with one finite hit and 99 nonhits can lose **every** hit while meeting the first bound. Neither guarantee conditions on a particular realized calibration sample or protects each fixed training path.

## A simple rule for unseen times

Let $s$ count finite labels appearing exactly once in $C$. Keep all seen times. Omit each unseen time with probability

$$
\min\left(1,\frac{\alpha n}{s+1}\right).
$$

If $S$ finite labels occur exactly once in $H$, only those $S$ held-out positions can be missed. Each leaves $s=S-1$. The exact risk given $H$ is $\min(\alpha,S/n)$, including zero when $S=0$. For protection among hits, replace $n$ in the rule by $1+\sum_{j=1}^d C_j$. For a finite held-out label this equals $H_{\rm hit}$, giving conditional risk $\min(\alpha,S/H_{\rm hit})$ when hits exist.

With a common uniform $U$, the first rule omits unseen times when $U(s+1)/n\le\alpha$. This randomizes within the lowest conformal score group of singleton finite labels and always retains the other groups. See [Vovk et al., equation (2)](https://arxiv.org/pdf/1603.04416#page=3) and [Xie et al., equation (7)](https://arxiv.org/pdf/2510.13037v2#page=6). At frequency zero the latter rounds the randomized rank upward, agreeing at integral $n\alpha$ after excluding the protected no-hit label from the singleton count. We claim no priority for the conformal construction. See the [prior studies](GRID_PRIOR.md).

## Maximizing the value of skipped failures

For planning, posit independent labels from a fixed distribution $q$ positive at every label, including $\infty$. A full check at $j$ costs $c_j\ge0$ and omission costs zero. Put $Q_j=q_\infty+\sum_{k=j+1}^d q_k$. The reference visits a **failing** check at $j$ exactly when $Y>j$. Thus the expected value of skipped failures is

$$
G=\mathbb E_q\sum_{j=1}^d c_j Q_j p_j(C).
$$

This credits neither a skipped passing check nor any work after it. Prices are additive. Unit prices count full checks. Equivalently, minimize the expected weighted size of the prediction set with deterministic label prices $c_jQ_j$. This connects the objective to [prior studies](GRID_PRIOR.md) of efficient prediction sets. The working law governs optimality. The risk constraints still apply if it is wrong and exchangeability holds.

**Optimum.** For each $H$, take the budget $B(H)$ from the chosen row of the table. For finite labels with $h_j>0$, allocate $y_j=h_jp_j(H-e_j)$ in order of decreasing

$$
v_j=c_j Q_j/q_j,
$$

breaking ties by earlier time. Fill to capacity $h_j$ until the budget runs out, splitting the last allocation if necessary. To keep seen times, use capacity $h_j\mathbf 1\{h_j=1\}$ instead. Mandatory times get zero capacity. Unused budget is allowed.

**Proof.** For $h_j>0$ the multinomial probabilities satisfy

$$
\Pr_q(C=H-e_j)=\Pr_q(H)\frac{h_j}{nq_j}.
$$

Each pair $(C,j)$ belongs to exactly one constraint, at $H=C+e_j$. Changing variables therefore gives

$$
G=\sum_H\frac{\Pr_q(H)}{n}\sum_{j\le d,\ h_j>0}v_j y_j.
$$

These are separate fractional knapsacks with $\sum_j y_j\le B(H)$. Moving any available mass from a lower value to a higher one improves the objective. The stated allocation attains the bound, since arbitrary marginal probabilities can be realized by independent coins.

**Small calibration sets force randomization.** At a given calibration histogram, the hit-conditional constraint applied to $H=C+e_j$ implies $p_j(C)\le\min(1,\alpha(1+\sum_{i=1}^d C_i)/(1+C_j))$. If fewer than 99 calibration starts hit, no deterministic rule using just this histogram may omit even one finite time under universal hit-conditional validity at 1%. A smaller error level or stronger validity promise makes it harder to eliminate work.

**Implementation.** No enumeration of histograms is needed. Let $a_j(h)$ denote the chosen capacity for count $h$, with $a_j(0)=0$. Sort once, and let $i\prec j$ mean that $i$ comes first in this order. On the observed calibration histogram use

$$
p_j(C)=\frac{\min\left\{a_j(C_j+1),\ \left[B(C+e_j)-\sum_{i\prec j}a_i(C_i)\right]_+\right\}}{C_j+1}.
$$

Only the candidate count increases in $C+e_j$, so one running sum suffices. Fix the order externally or verify the full criterion for a fitted rule. For example, with $n=2$, $\alpha=1/2$ and a random permutation of $(1,2)$, each fixed order loses one of the two possible first hits. Always ranking the unseen time first loses both.

**Equal risk, different savings.** Take two optional checks, $m=1$, $\alpha=1/2$, unit prices, and $q$ uniform on $1,2,\infty$. Use the all-start budget and keep seen times. The scores are $2,1$.

| Calibration label | Uniform unseen skip probabilities $(p_1,p_2)$ | Ordered probabilities $(p_1,p_2)$ |
|---|---|---|
| $1$ | $(0,1/2)$ | $(0,0)$ |
| $2$ | $(1/2,0)$ | $(1,0)$ |
| $\infty$ | $(1,1)$ | $(1,1)$ |

Averaging $(p_1+p_2)/3$ over rows gives miss risk $1/3$ for both. Averaging $(2p_1+p_2)/3$ gives $G=1/2$ versus $5/9$. This is a finite counterexample to optimality of equal sharing for check savings.

## Pricing a missed first hit

Let $W$ be mean reference cost, $r=\Pr_q(Y<\infty)$, $Z$ actual cost and $J$ the indicator of a verified hit. Suppose a miss at $j$ incurs at most $d_j$ in additional work after that time. Under the working law, for any target price $R\ge0$,

$$
\mathbb E_q[Z-RJ]\le W-Rr-
\mathbb E_q\sum_{j=1}^d q_j\big(v_j+c_j-d_j-R\big)p_j(C).
$$

Indeed a miss saves the passing check, adds at most $d_j$ and loses at most one success. The bound is tight if all maximal charges and no recoveries are jointly possible. To minimize this upper bound, sort by the adjusted scores in parentheses and stop at nonpositive values. A nonpositive bound certifies $\mathbb E_q Z/\mathbb E_q J\le R$ only when $\mathbb E_q J>0$.

For example, with unit prices, no training costs and uniform $q$ on the $d+1$ labels, $W=[d(d+1)/2+d]/(d+1)$ and $r=d/(d+1)$. At the direct price $R_0=(d+3)/2$, even assigning **zero** cost to continuation gives adjusted scores $d-j+2-R_0$. Omitting late checks can be unfavorable. The actual price of continuing may depend on the entire schedule.

## Worst-case continuation on the same grid

Now let training run until a retained check passes or the horizon, even if no checks remain. Its cumulative cost to $i$ is $b_i$, nonnegative and nondecreasing, with $b_\infty$ the horizon cost. A retained check costs $c_j$ whenever reached. Fix any working probabilities $\pi_C$ of calibration histograms and $q_i=\Pr(Y=i\mid C)$ for this section, suppressing the dependence on $C$. The schedule is drawn before the new start, independently of its path given $C$. We optimize over schedules with the histogram guarantees above. The worst case ranges over all **post-hit** outcomes consistent with these first-hit probabilities.

**Claim.** For fixed omission probabilities with positive probability of retaining the first hit, one shared uniform draw per schedule minimizes the worst-case ratio of expected cost to expected verified hits. Omit $j$ exactly when $U\le p_j(C)$. This weakly improves on independent omission coins.

**Proof.** Every later check can fail after a missed first hit. This continuation simultaneously maximizes work and minimizes successes for every schedule, because an additional pass can only stop work sooner and add a success. Fix $C$ and abbreviate $p_j=p_j(C)$. Let $A_i$ denote omission of $i$. Under this worst case the success probability and expected training cost are

$$
J_C=\sum_{i=1}^d q_i(1-p_i),\qquad
T_C=\sum_{i\in\{1,\ldots,d,\infty\}}q_i b_i+
\sum_{i=1}^d q_i p_i(b_\infty-b_i).
$$

Neither depends on how omissions are coupled. A retained check at $j$ is reached if $Y\ge j$ or if the earlier first hit was omitted. Its contribution gives total expected validation cost

$$
V_C=\sum_{j=1}^d c_j\left[
 (1-p_j)\Pr(Y\ge j\mid C)+
 \sum_{i<j} q_i\Pr(A_i\cap A_j^c\mid C)\right].
$$

Every joint term is at least $[p_i-p_j]_+$ since the intersection of $A_i$ and $A_j$ has probability at most $\min(p_i,p_j)$. With one uniform draw the term is the length of $(p_j,p_i]$, zero for $p_j\ge p_i$. This attains every lower bound at once. All coefficients are nonnegative and the denominator is fixed, proving the claim.

Relative to independent coins, the reduction in worst-case cost given $C$ is exactly

$$
\sum_{i<j} q_i c_j\big[\min(p_i,p_j)-p_i p_j\big].
$$

The worst-case qualification matters. If two checks both pass and $p_1=p_2=1/2$, shared randomness detects a pass with probability $1/2$ while independent draws give $3/4$.

**Exact program.** In $V_C$ substitute $z_{Cij}$ for each joint term, imposing $z_{Cij}\ge0$ and $z_{Cij}\ge p_i(C)-p_j(C)$. Subject to the histogram constraints, $0\le p_j(C)\le1$ and any mandatory checks, minimize

$$
\frac{\sum_C\pi_C(T_C+V_C)}{\sum_C\pi_C J_C}
$$

over positive denominators. The epigraph bounds are exact because the shared uniform realizes their smallest feasible values. This is a linear-fractional program. To get a single linear program set $t=1/\sum_C\pi_CJ_C$, $x_{Cj}=t p_j(C)$ and $w_{Cij}=t z_{Cij}$. Multiply each constraint and the numerator by $t$, replacing constants by their multiples of $t$ and scaled variables by $x,w$. Require $t\ge0$ and

$$
\sum_C\pi_C\sum_{i=1}^d q_i(t-x_{Ci})=1.
$$

Normalization forces $t>0$. Divide by $t$ to recover the schedule probabilities. The program is feasible whenever the reference has positive hit probability. Its size can grow combinatorially in the number of histograms.

**Counterexample to optimizing failures alone.** In the two-check example, set training cost to zero. The ordered unseen rule checks both times, only time 2, or neither depending on the calibration label. The corresponding worst-case expected costs are $5/3,1,0$ and success probabilities $2/3,1/3,0$. The ratio is $(8/9)/(1/3)=8/3$, worse than the direct $5/2$. In fact, either fixed one-check schedule costs 1 for success probability $1/3$. The empty schedule contributes zero to both totals. Since the test label is independent of calibration, no mixture beats checking both times.

These prices assume passive monitoring, additive costs and unconstrained post-hit failures. The optimization under a working law gives no measured speedup. Charge calibration, fitting and scheduling separately.

The certificate concerns one schedule and one new start. For simultaneous protection across several schedules or starts, allocate levels whose sum meets the desired bound and require each individual guarantee. Reusing calibration can correlate errors. Selecting a schedule after seeing calibration outcomes needs its own validity argument.
