# Break-even prices for paid looks

A screen can save work in two ways. It can reject an unsuitable candidate early, or it can give up on screening and go straight to full evaluation. The first saves items. The second saves the cost of further decisions. This appendix separates the two effects for nested observations. The [panel analysis](PANELS.md) imposes additional sampling and cost restrictions.

## Decisions, risk and accounting

A candidate has a hidden state drawn from a population. Full evaluation gives the correct decision. A screen can first inspect one of $d$ nested observations, called looks, with information $\mathcal F_1\subseteq\cdots\subseteq\mathcal F_d$. Any later look contains all the earlier information, including when earlier looks were skipped. The state and observations do not change with the choice of looks. At a look the screen can stop with a decision, pay for a later look, or complete the evaluation. The state determines whether an early decision is correct.

* **Risk.** For each state and wrong decision, record the probability of stopping with that decision at any look. The vector of these total probabilities must lie in a fixed set closed under coordinatewise decreases. The constraint may include states of population mass zero. A cap on the sum of wrong decisions in each state qualifies. Per-look error allowances and bounds conditional on stopping need separate arguments.
* **First look.** Every screen takes a first look fixed in advance. A committed screen fixes its entire increasing list and proceeds through it until a stop or the end. An adaptive screen can complete early or jump to a later look. A random choice of first look or committed list must satisfy the caps conditional on that choice. Private randomization within a chosen design is allowed. Full evaluation without screening is a separate option of value zero.
* **Value.** A correct stop at $i$ earns $g_i\ge0$ relative to completing after the same looks. Completion and wrong stops earn zero. No ordering of the $g_i$ is required. Each visited look costs $r_i\ge0$. On a wrong stop a committed list also pays for the unvisited remainder of its list. The adaptive upper bounds require only that all visited looks be charged. This conservative accounting for committed lists excludes benefits from missing a success. It is a score for one evaluation, distinct from an elapsed training time.

Write $B$ for expected gross earnings, $L$ for the number of charged looks and $V$ for expected net savings. At a common price $r$, $V=B-r\mathbb E L$. The critical price of a class of screens is $\sup B/\mathbb E L$ over its admissible members. A strict gain requires a price below that threshold.

Let $s_i$ be the supremum probability of a correct early decision using look $i$ alone. Define $a=s_0$ analogously for a decision based on a private coin with no information. A single look can ignore its observation and use this coin. Fix an upper bound $b$ and put
$$
0\le a\le s_1\le\cdots\le s_d\le b\le1,\qquad G=\max_i g_i s_i>0.
$$
For a one-sided gate, a fraction $\varphi>0$ fails. Only early rejection earns a reward, and only on failures. Its probability on each passing state is at most $\alpha$. Then $a=\varphi\alpha$, $b=\varphi$ is valid and $s_i=\varphi\pi_i$, where $\pi_i$ is the best conditional rejection probability on failures.

**Reduction to one look.** Write $S_i$ for the population probability of a correct stop by index $i$, with $S_0=0$. At $i$ simulate all moves through that index, returning the original decision if the screen has stopped, and completing otherwise. Nestedness makes this possible. Each wrong-decision probability can only decrease, so $S_i\le s_i$. This reduction applies even when the original rule jumps over $i$.

## Theorem 1. The critical price of a committed list

For a list $i_1<\cdots<i_m$, set $x_j=S_{i_j}$ and $x_0=0$. Under the wrong-stop charge above,
$$
V\le\sum_{j=1}^m (1-x_{j-1})(g_{i_j}s_{i_j}-r_{i_j}).
$$
Thus some committed list has positive value exactly when some single look does. At a common price $V\le(G-r)\mathbb E L$ and the critical price over all lists equals $G$.

**Proof.** The charge at position $j$ is due with probability $1-x_{j-1}$. The probability of a new correct stop is $x_j-x_{j-1}\le x_j(1-x_{j-1})\le s_{i_j}(1-x_{j-1})$. Multiply by the reward and subtract the charge. Summing proves the bound. Any strict one-look gain is achievable by a list of length one. $\square$

**Why the conventions matter.** Suppose the population consists of failures, with an error cap $1/4$ on a passing state. The first observation is uninformative, the second perfect and the rewards are $4,1$. Then $G=1$. With a pooled cap, a lottery could choose look one and always reject with probability $1/4$, and otherwise choose look two and decide perfectly. Its expected reward is $7/4$ for one charge. The first branch violates the conditional cap.

For the wrong-stop charge, take $0<\varphi,\alpha<1$. A free first look with zero reward flags each passing state with probability $\alpha$ and never flags failures, and the screen rejects exactly these, wrongly. A perfect second look costs $\varphi$ and pays one for a correct rejection. Both single looks break even. If the second look were charged only on actual visits, the list would earn $\varphi(1-\varphi)\alpha>0$ solely by avoiding charges on the errors.

## Theorem 2. A sharp factor for adaptive rules

Let $d\ge2$ and $0<a\le b\le1$. Define
$$
F_d(u)=1+(d-1)(1-u^{1/(d-1)}),\qquad
U_d(a,b)=\max_{a\le S\le b}\frac{F_d(a/S)}{1+S-a}.
$$
When every look costs at least $G U_d(a,b)$, no adaptive rule earns a positive net saving. For every such $d,a,b$, a finite nested experiment with $s_0=a$ and $s_d\le b$ attains the critical price $G U_d(a,b)$ at a common price per look. The construction allows freely chosen rewards and a guarded state of population mass zero.

**Proof of the bound.** Condition on the first index $f$ if necessary. Let $S=S_d$. The reduction to one look implies
$$
\frac{B}{G}\le\sum_{i=f}^d\frac{S_i-S_{i-1}}{\max(a,S_i)}.
$$
If $S\le a$, this is at most one and at least one look is charged. Otherwise put $x=\max(a,S_f)$. For $S_f\ge a$ the first summand is one. For $S_f<a$, let $j$ be the first index with $S_j\ge a$. The sum through $j$ is
$$
\frac{S_{j-1}}a+1-\frac{S_{j-1}}{S_j}
\le 1+\left(1-\frac a{S_j}\right).
$$
Thus the bound consists of one plus at most $n=d-1$ terms of the form one minus a ratio. Their ratios have product $x/S$. Pad with ratios equal to one and apply the arithmetic-geometric mean inequality to obtain $B/G\le F_d(x/S)$.

Every candidate pays for the first look and every later correct stop pays for at least one more. Thus $\mathbb E L\ge1+S-S_f\ge1+S-x$. For fixed $S$, the ratio $h(x)=F_d(x/S)/(1+S-x)$ is nonincreasing. Indeed, with $u=(x/S)^{1/n}$, the sign of its derivative is the sign of
$$
S[(n+1)u^{n-1}-(n-1)u^n-1]-1.
$$
The bracket is nondecreasing for $0<u\le1$ and equals one at $u=1$. Hence $B/(G\mathbb E L)\le h(a)\le U_d(a,b)$. The bound survives averaging over conditionally admissible designs. $\square$

**Attaining the bound.** Take a one-sided gate with failure probability $b$, cap $\alpha=a/b$, one failing state, a clear pass with mass $1-b$ and a borderline pass with mass zero. Choose any profile $a=x_1\le\cdots\le x_d=S\le b$ and write $Q_i=x_i/b$.

* The first look reveals a label $J$. Clear passes always display $\ast$. Failures and borderline passes both display $j$ with probability $Q_j-Q_{j-1}$ for $2\le j\le d$, and display label zero with the remaining probability $1-Q_d+\alpha$.
* For $J=j\ge2$, look $j$ reveals whether the candidate fails. All later looks retain this information. No further information arrives on the other paths.
* Complete on $\ast$. On zero, reject with probability $\alpha/(1-Q_d+\alpha)$ and otherwise complete. On $J=j\ge2$, jump to $j$ and reject exactly the failures.

A borderline pass is rejected with probability $\alpha$ and a clear pass is never rejected. At $i$ the fraction $Q_i-\alpha$ of failures is already identifiable. The unrevealed failure observations have identical masses under the borderline law, so a single look can add at most $\alpha$. The coin on label zero attains that allowance. Thus $s_i=x_i$. Set $g_i=1/x_i$, giving $G=1$. The adaptive rule has
$$
B=1+\sum_{i=2}^d(1-x_{i-1}/x_i),\qquad \mathbb E L=1+S-a.
$$
A geometric profile $x_i=a(S/a)^{(i-1)/(d-1)}$ attains $F_d(a/S)$ in the numerator. Choose $S$ to maximize the ratio. $\square$

**Unlimited grid size.** As $d$ increases, $F_d(u)$ increases to $1-\ln u$. Taking suprema over $d$ and $S$ in either order gives
$$
U(a,b)=\max_{a\le S\le b}\frac{1+\ln(S/a)}{1+S-a}.
$$
For $a<1$ the derivative has the sign of $(1-a)/S-\ln(S/a)$. Its unique zero is $S_*=(1-a)/W(1/a-1)$, with $W$ the principal Lambert function. The maximum is at $\min(b,S_*)$. If $b\ge S_*$ it equals $W(1/a-1)/(1-a)$. In particular $S_*\le1$ by $\ln(1/a)\ge1-a$. If $a=b=1$ the factor is one. If $a=0$ the crude bound $B\le dG$ still holds by summing the separate one-look bounds.

The numerator $F_d$ is the ratio form of the [Hill and Kertz bound](https://digitalcommons.calpoly.edu/rgp_rsr/57/) for bounded dependent observations. The cost calculation also needs the lower bound on charged looks and a construction that simultaneously attains both bounds. These worst cases need not arise on a uniform panel.

## Theorem 3. Net savings below and above break-even

Fix $0<a\le b\le1$, $d\ge2$ and a common normalized price $\rho=r/G\ge0$. Consider the supremum of $V/G$ over nested experiments with $s_0=a$, $s_d\le b$, and screens taking a first look. If the option of no screen is included, take the maximum with zero.

For committed lists at $0\le\rho<1$ this supremum is
$$
V_d(\rho)=1-\rho+\max\sum_{i=2}^{m}
\left[1-\frac{x_{i-1}}{x_i}-\rho(1-x_{i-1})\right],
$$
where $1\le m\le d$ and $a=x_1\le\cdots\le x_m\le b$. At $\rho\ge1$ it is $1-\rho$. For adaptive rules at any price it is
$$
\max_{a\le S\le b}\left[F_d(a/S)-\rho(1+S-a)\right].
$$
For unbounded $d$ the adaptive formula uses $1+\ln(S/a)$ in place of $F_d(a/S)$.

**Proof.** For a committed list use its cumulative correct-stop probabilities in the proof of Theorem 2, charging $1-S_{i-1}$ in expectation at each scheduled index after relabeling the list in order. If $S\le a$, one term suffices. If the first cumulative probability exceeds $a$, lowering it to $a$ leaves the first upper bound at one and increases the next term weakly, since its derivative in the preceding probability is $\rho-1/x_2\le0$. If the first probability is below $a$, use the crossing inequality in Theorem 2. Retain the first charge and the charge at the crossing, which is at least $1-a$, and drop all intervening charges. The resulting bound has the stated form. At $\rho\ge1$ use Theorem 1 and $\mathbb E L\ge1$.

For any displayed profile, apply the label construction of Theorem 2 to the first $m$ indices. Ignore unused indices by repeating the information with zero rewards. Visit all $m$ looks unless rejecting. Use the same coin on label zero, and reject revealed failures at their respective indices. The cumulative correct-stop probabilities are exactly $x_i$. This attains the committed value. A single uninformative look suffices when $m=1$. [Proposition 6](PANELS.md) also treats uniform panels.

For an adaptive rule with $S>a$, the bound $F_d(x/S)-\rho(1+S-x)$ is convex in $x\in[a,S]$. Its maximum occurs at $a$ or $S$. The latter gives $1-\rho$, already covered by taking $S=a$ in the formula. The geometric label construction attains every term of the maximum. $\square$

**Computing the committed value.** For $0<\rho<1$, even with an unlimited number of allowed looks the maximum needs at most
$$
M=1+\left\lceil\frac{\ln(b/a)}{-\ln(1-\rho)}\right\rceil
$$
profile points. To see this, remove duplicates and consider three successive values $x<y<z$. The gain from retaining $y$ is
$$
(1-x/y)(1-y/z)-\rho(1-y).
$$
This is nonpositive if $x/y\ge1-\rho$, since $z\le1$. In a shortest maximizing profile for a finite budget, the first $m-2$ ratios are therefore strictly below $1-\rho$. Their product is at least $a/b$, proving the bound for every budget and hence for their supremum. This bounds the size of an extremal profile across experiments. It does not limit the number of useful looks in a particular experiment.

On a uniform grid of log probabilities with spacing $\delta$ including both endpoints, the discretization loss for a maximizing profile of size $m$ is at most $(m-1)\delta^2/2$ in exact arithmetic. For $m\ge2$ the final point maximizes the last term at $b$, and in a shortest profile every interior point is stationary. Round the log coordinates down to the grid. Along the line from the optimum to its rounding, the second derivative of each negative ratio is bounded below by $-\delta^2$, as adjacent displacements differ by at most $\delta$ and each ratio stays at most one. The remaining exponential term is convex. Taylor's formula gives the bound, and removing any duplicates only helps.

**Table 1.** Net savings in units of $G$ at $a=0.01$, $b=1$. The first five value columns are committed envelopes. The last allows adaptive jumps and arbitrarily many looks.

| Price $\rho$ | One | Two | Three | Five | Unlimited | Adaptive |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.000 | 1.990 | 2.800 | 3.735 | 5.605 | 5.605 |
| 0.10 | 0.900 | 1.791 | 2.511 | 3.283 | 3.795 | 5.406 |
| 0.25 | 0.750 | 1.4925 | 2.079 | 2.615 | 2.733 | 5.108 |
| 0.50 | 0.500 | 0.995 | 1.364 | 1.549 | 1.549 | 4.610 |
| 0.75 | 0.250 | 0.4975 | 0.6575 | 0.668 | 0.668 | 4.113 |

The [calculation](price/price.py) uses 3,001 grid points. For positive prices in the table, $M\le45$, so the grid error is at most $0.000052$ before display rounding and floating-point error. The two-look expression is explicit. For three looks at $\rho=0.75$, $x_2=\sqrt{a/(1-\rho)}=0.2$ gives the exact maximum. With free looks, geometric spacing is optimal and the unlimited value is $1+\ln(b/a)$.

**Growth with small $a$.** Write $V_\infty=\sup_d V_d$. For $0<\rho<1$ let $\kappa\in(0,1)$ solve $\kappa(1-\ln\kappa)=1-\rho$, the inverse of the boundary studied by [Saint-Mont](https://arxiv.org/abs/1408.6731). Put $C=1-\rho-\kappa$. Then
$$
\kappa(1+\ln(b/a))\le V_\infty
\le 1-\rho+\kappa\ln(b/a)+C(b-a).
$$
For $0<x\le y\le1$ write $q=x/y$. The increment $1-q-\rho+\rho qy$ is at most $\kappa\ln(1/q)+C(1-q)y$. Both sides are affine in $y$. At zero the inequality follows by minimizing $\kappa\ln(1/q)+q$ at $q=\kappa$. At one use $1-q\le\ln(1/q)$. Summing telescopes. Conversely, starting at $a$ one may take $\lfloor\ln(b/a)/\ln(1/\kappa)\rfloor$ steps with ratio $\kappa$, each earning at least $C=\kappa\ln(1/\kappa)$. This gives the lower bound.

## Proposition 4. Learning from complete counts

Assume $m$ independent identically distributed final panel counts, known prices and a fixed family of admissible committed screens. A screen rejects on crossing a lower count threshold at a planned look, possibly with randomized ties. Its rewards are nonincreasing along the list. For each screen let $v(k)$ denote expected net saving conditional on final count $k$, averaging over a fresh uniform order and private coins. Suppose $\max_k v(k)-\min_k v(k)\le R$ for every screen. Include direct completion at value zero.

Choose a screen maximizing the empirical average of $v$ over the observed counts. Expected regret against the best population choice is at most $R\sqrt{\pi/(8m)}$. For one-look screens one may take the largest available reward for $R$.

**Proof.** Couple the panels by turning one more uniformly chosen error into a correct answer as $k$ increases, keeping the same private coins. Every prefix count increases weakly. On failing candidates a rejection moves later or disappears, reducing the reward and increasing the charges weakly. At the passing threshold the reward becomes zero and the whole list is charged. Hence $v(k)$ is nonincreasing.

Write $P_m,P$ for empirical and population averages and $\hat v$ for the selected function. The empirical value of a fixed population optimizer is unbiased, so expected regret is at most $\mathbb E[(P_m-P)\hat v]$. A limiting sequence of fixed competitors gives the same inequality if a population optimum is not attained. By summation by parts, simultaneously for all screens,
$$
(P_m-P)v=\sum_{k=0}^{N-1}(v(k)-v(k+1))(\hat F(k)-F(k))\le R D^+,
$$
where $D^+=\sup_k(\hat F(k)-F(k))$ and $\hat F,F$ are the count distribution functions. The one-sided inequality of [Massart](https://doi.org/10.1214/aop/1176990746) gives $\Pr(D^+>u)\le e^{-2mu^2}$ when the right side is at most one half. Integrating this bound and using probability one below that cutoff gives $1.045/\sqrt{2m}<0.74/\sqrt m$. [Reeve, Corollary 1](https://arxiv.org/abs/2403.16651) allows all $u>0$. Integration over the full half-line gives $\sqrt{\pi/(8m)}$. $\square$

**Rate lower bound.** Take a two-item panel with a pass requiring both items correct. Put all mass on counts zero and two. One look at the first item distinguishes these counts. Reject an error for reward $R$ at price $R/2$, or choose full evaluation. Let the failure probability be $1/2\pm1/(4\sqrt m)$. For a learner choosing between these two actions, choosing the wrong one costs $R/(4\sqrt m)$ under either law. For the two sample laws with masses $p,q$, the affinity $A=\sum\sqrt{pq}$ satisfies $A^2=(1-1/(4m))^m\ge3/4$. Cauchy-Schwarz on $(\sqrt p-\sqrt q)(\sqrt p+\sqrt q)$ bounds total variation by $\sqrt{1-A^2}\le1/2$. Thus the sum of the two decision error probabilities is at least $1/2$, so at least one law gives expected regret at least $R/(16\sqrt m)$.

The guarantee concerns exact conditional averages and independent final counts. Checkpoints within the same training start can be dependent. Estimated prices, interval-based abstention and adaptive jumps require separate analysis.

## A cost for launching every chunk

**Proposition A.1.** Suppose a nonempty chunk of $h$ items costs $ch+r$ with $c>0$. Assume $0<n_1<\cdots<n_d<N$. Direct completion pays for one launch too. The critical launch cost is the supremum of $r\ge0$ for which positive value is possible, since the reward now depends on the cost. In the score that credits only correct stops, rejection at $n_i$ avoids a suffix worth $w_i+r$ where $w_i=c(N-n_i)$. Every intermediate look costs $r$. More generally allow arbitrary nonnegative base rewards $w_i$, retaining this same dependence on $r$. Assume $d\ge2$, $0<a\le b\le1$, $a<1$, and
$$
0<C_1=\max_i \frac{w_i s_i}{1-s_i}<\infty.
$$
Use zero for a term with $s_i=1$ and $w_i=0$. If $s_i=1$ with $w_i>0$, a single look can profit at any finite price, and we exclude that case.

Committed lists have critical launch cost $C_1$. For adaptive rules the critical launch cost $C_*$ satisfies
$$
\frac{C_*}{C_1}\le
\frac{F_d(a/z)-z}{1-a},\qquad z=\min(b,a^{1/d}).
$$
This is sharp over general nested experiments with freely chosen base rewards. As $d$ grows the bound increases to $(1+\ln(b/a)-b)/(1-a)$. No assertion of sharpness on a uniform panel is needed.

**Proof.** The single-look supremum at $i$ is $(w_i+r)s_i-r$. Apply Theorem 1 at each price with rewards $w_i+r$. This gives the committed result with the same error accounting as before.

For adaptive screens, write $S$ for total correct-stop probability, $B_0$ for expected base reward, and $x=\max(a,S_f)$ as in Theorem 2. Net value is $B_0-r(\mathbb E L-S)$. The launch avoided at a correct rejection explains the subtraction of $S$. From $w_i/C_1\le1/s_i-1$, the same argument as in Theorem 2, now subtracting the cumulative increments once, gives
$$
B_0/C_1\le F_d(x/S)-S,\qquad \mathbb E L-S\ge1-x
$$
when $S>a$. If $S\le a$ use $B_0/C_1\le (1/a-1)S\le1-S$. If $x=1$, then $S_f=1$ and no positive base reward is possible. Otherwise the numerator is convex in $x$ while the denominator is affine. At $x=S$ the numerator equals $1-S$. Interpolation between $a$ and $S$ therefore bounds their ratio by the larger endpoint ratio, including when both functions vanish at $S=1$. The endpoint at $a$ gives the maximum after optimizing over $S$. The derivative of $F_d(a/S)-S$ is $(a/S)^{1/(d-1)}/S-1$, giving $S=z$.

For equality use the geometric profile ending at $z$ in the label construction and set $w_i=1/x_i-1$. The single-look threshold equals one. The base reward reaches $F_d(a/z)-z$ while the mean number of extra launches equals $1-a$. Taking the limit proves the last assertion. $\square$

**Interpretation.** If all candidates eventually undergo full validation, launching two chunks incurs one extra launch. On a correct rejection at the first look only one chunk is launched, the same as under direct validation. Treating a read as an additional fixed toll even on such a rejection would change the threshold. The formula uses a fixed price per chunk irrespective of batch size. It cannot be applied to a nonlinear cost curve without checking that assumption.

## Learning from training starts of unequal length

**Proposition A.2.** Assume $m$ independent, identically distributed training starts. A start contributes $0\le L\le H$ complete checkpoint counts. The integer $H>0$ is deterministic. Dependence within a start is arbitrary, including dependence of $L$ on the counts. Assume $p=\mathbb E L/H>0$. Let $P$ be the count law obtained by weighting starts by their length and then taking a uniform count within a start. In particular,
$$
Pv=\frac{\mathbb E\sum_{j=1}^{L}v(K_j)}{\mathbb E L}.
$$
Take a fixed family of monotone nonincreasing scores as in Proposition 4, with range at most $R$ for each score. Suppose the population means across policies, including direct completion, lie in an interval of width $W$. If $|v|\le R$ for every policy then one may take $W=2R$. Assume that empirical maximizers exist. Choose a policy maximizing the sum of scores over all recorded counts, with arbitrary tie breaking when no counts are present. Its expected regret per check is at most
$$
\frac{R\sqrt{\pi/8}+(W/2)\sqrt{1-p}}{\sqrt{mp}}.
$$
If the maximization uses approximate scores within $\epsilon$ of the true scores at every recorded count for every policy, add $2\epsilon$ to the bound. This requires a uniform bound on the score error, even when it is estimated on the same records.

**Proof.** Write $A_m(v)$ for the sum of scores divided by $mH$, and $A(v)=pPv$ for its expectation. Unbiasedness for a fixed benchmark reduces expected regret times $p$ to an upper bound on $\mathbb E\sup_v[A_m(v)-A(v)]$. For approximate scores, comparison to the true empirical optimum adds at most $2\epsilon\sum_i L_i/(mH)$ before taking expectations.

Independently select a uniform slot from $1,\ldots,H$ for each start. A slot above $L$ contributes zero. The conditional expectation of the resulting sample mean, given all the starts, is $A_m(v)$. Moving the supremum inside this conditional expectation can only increase the bound. The number $M$ of occupied slots is binomial with parameters $m,p$. Given $M$, the occupied counts are independent draws from $P$. Denote their average score by $P_Mv$. The deviation after slot selection is
$$
(M/m)(P_M-P)v+(M/m-p)Pv,
$$
with first term zero for $M=0$. Proposition 4's summation by parts bounds the expected supremum of the first term by $R\sqrt{\pi/8}\,\mathbb E\sqrt M/m\le R\sqrt{\pi p/(8m)}$. Center the population means at the midpoint of their interval. The center contributes zero in expectation. The expected supremum of the second term is at most $(W/2)\sqrt{p(1-p)/m}$ by the variance of the binomial. Divide by $p$. $\square$

**Lower bound.** For $mp\ge1$, let a start be empty with probability $1-p$. Otherwise it consists of $H$ identical counts from the two-item example of Proposition 4, now using failure probabilities $1/2\pm1/(4\sqrt{mp})$. The one-start affinity of the two laws is
$$
1-p+p\sqrt{1-1/(4mp)}\ge1-1/(4m).
$$
The squared affinity for $m$ starts is at least $(1-1/(4m))^{2m}\ge9/16$. The total variation bound in Proposition 4 then shows that some law gives expected regret at least $(1-\sqrt7/4)R/(8\sqrt{mp})$ for any learner choosing between those two actions. Thus repetition within starts cannot justify using the raw number of checkpoints in an independent-count bound.

**Scope.** The random slot is only a proof device. The selector uses every count. The lower bound concerns the stated broad class of count streams, which permits empty starts and repeated passing counts. A first-hit experiment imposes more structure. The upper bound still applies if starts are independent with a common law and scores have the specified monotonicity. It does not give coverage for a change in count law between studies.
