# Recovering the first hit under sparse validation

Fix one task, training rule, learning rate, progress panel and target. A start determines a potential training path through update 80. Checking the panel must leave that path unchanged, including random draws. Dense monitoring checks $G=\{0,5,\ldots,80\}$. Sparse monitoring checks a subset containing both endpoints, possibly chosen online. A hit means an observed score at least as high as the target. Accuracy may fall again.

## When does skipping checks save time?

On the same starts, let $T_j$ be total elapsed time, $V_j$ time spent validating, $U_j=T_j-V_j$ and $S_j$ the number of solves for dense $D$ and sparse $A$. Include failed attempts. Charge extra updates, feature extraction and scheduling to $U_j$. Any setup costs included in the comparison also belong there.

**Break-even identity.** Every sparse solve is a dense solve. Write $M=S_D-S_A$ for permanently lost solves, and $R_D=T_D/S_D$. If both solve counts are positive,

$$
\frac{T_A}{S_A}<R_D
\quad\Longleftrightarrow\quad
V_D-V_A>(U_A-U_D)+R_D M .
$$

Substitute $S_A=S_D-M$ and $T_j=U_j+V_j$ and multiply through. A skipped crossing recovered later contributes no lost solve, but training continues until detection. An entirely missed transient crossing incurs extra updates and loses one solve. Counting skipped checks alone misses both effects. Report a zero-solve ratio as undefined.

The same identity holds for finite mean per-start times and success probabilities with one-time setup excluded. For iid restarts of a fixed rule with success probability $p>0$, expected time to success solves $R=\mathbb E[T]+(1-p)R$. Each failure triggers an independent restart. This gives the [restart objective in Streeter, Lemma 1](https://arxiv.org/pdf/1902.08285#page=3), allowing arbitrary dependence between time and success within a start.

## Calibrating a schedule to preserve the first hit

Condition throughout on the pilot and fitting data. Freeze the target, learning rate, training rule and each nested schedule family before calibration. For a potential path $x$, let $A_0(x)\subseteq\cdots\subseteq A_J(x)=G$ be its possible check times, defined as if training ran through 80. Every set contains 0 and 80. Choose the rate separately per task by minimizing total pilot elapsed time divided by successes, with every failed run charged. The recorded choices are 0.012 for Letter and 0.003 for ISOLET. Compare each schedule with **Dense** at its own task’s chosen rate. The **Original** Letter baseline at 0.003 changes the training path, so the paired identity does not apply to that comparison.

- **Repaired.** Fit BestMask on 64 separate complete training paths, continuing past the first hit. Enumerate all $2^{15}=32{,}768$ choices of interior checkpoints and minimize modeled cost per detected success, including delayed hits. Price updates and checks at the rounded median per-path costs $(T-V)/80$ and $V/17$, respectively. A mask with zero solves has no finite objective. If all fail, use dense. Starting from the fitted mask, add omitted checkpoints by decreasing dense first-hit frequency on those paths, breaking ties later first. The argument allows arbitrary optimization on fitting data before calibration.
- **Tail.** Start with the endpoints and insert the remaining times from latest to earliest.
- **Adaptive.** At each interior checkpoint use the deficit $320-\sum_{i=t-4}^t c_i$, where $c_i$ counts correct predictions on the 64 training examples just before update $i$. Check at $t$ if the deficit is at most $r$, for $0\le r\le J=320$. These inputs are available before paying for validation and are unchanged by the check history. More general rules that react to past validations need a separate nesting argument.

Define $H$ as the dense first-hit time, infinite for a miss. The minimum radius recovering that first hit on a success is $B=\min\{r:H\in A_r(x)\}$. In the adaptive case this equals the deficit at an interior hit and zero at an endpoint. Dense histories truncated at the first hit suffice to compute the score when the needed training features were logged. They cannot generally tell whether a skipped hit would be recovered later.

Use 128 new dense calibration starts per task with minibatch statistics recorded up to detection. Compute scores separately for each family on the $m$ dense successes. For $\alpha=0.05$, deploy the radius

$$
k=\lceil(m+1)(1-\alpha)\rceil,\qquad
\widehat r=B_{(k)},\qquad B_{(m+1)}=J .
$$

The last rank selects dense monitoring, including when $m=0$. Adaptive still pays for its training statistics in that case. We apply [split conformal calibration of nested sets, Gupta et al., §2](https://arxiv.org/pdf/1910.10562#page=5) to first-hit times.

**Marginal retention.** Assume dense success has positive probability. Conditional on the pilot and fit, $m$ and dense success of a new start, assume the $m+1$ successful scores are exchangeable. This holds for iid starts with a fixed calibration cohort size. Then

$$
\Pr(H_{\rm new}\in A_{\widehat r}(X_{\rm new})\mid H_{\rm new}<\infty,m,\text{pilot, fit})
\ge k/(m+1)\ge 1-\alpha .
$$

Here $X_{\rm new}$ is the new path. Break ties uniformly at random for the proof. The new rank is uniform, and rank at most $k$ implies inclusion with ties retained. Thus the bound averages over calibration and the new successful start. It controls both delay and permanent loss through their union. The guarantee holds separately for Repaired, Tail and Adaptive. It is neither simultaneous across families nor conditional on a realized calibration set, subgroup or post-calibration winner. Select the model on pilot data or recalibrate independently after selection.

## Consequences for repeated use of one calibrated rule

Now assume iid starts and condition on the pilot, fit and $m$. Let $F$ be the score CDF given dense success, $p$ the dense solve probability and $q=F(\widehat r)$. For $k\le m$, drawing scores by inverse CDF from independent uniforms gives $q\ge U_{(k)}$, with $U_{(k)}$ distributed as $\mathrm{Beta}(k,m+1-k)$. This coupling handles atoms. See [Hulsman, Proposition 5](https://arxiv.org/pdf/2210.14735#page=17).

- **Higher confidence option.** To ensure $q\ge1-\alpha$ with probability at least $1-\delta$ over calibration, use the smallest rank $j\le m$ with $\Pr\{\mathrm{Binomial}(m,1-\alpha)\ge j\}\le\delta$, falling back to dense if none exists. Indeed $U_{(j)}<1-\alpha$ needs at least $j$ uniforms below that level. This is the [binomial tolerance criterion in Vovk, Proposition 2b](https://arxiv.org/pdf/1209.2673#page=6).
- **Restart overhead.** For the original rank $1<k\le m$, sparse success probability $p_A$ is at least $pq$. Integrating the inverse against the beta density gives $\mathbb E[1/U_{(k)}]=\mathrm B(k-1,m+1-k)/\mathrm B(k,m+1-k)=m/(k-1)$, so $\mathbb E[1/q]\le m/(k-1)$. Hence $\mathbb E[1/p_A]\le m/((k-1)p)$. This averages the expected number of attempts per solve over calibration, with a single rule reused throughout each restart sequence.

Let $W_j$ denote expected training updates per solve for a fixed rule. Dense monitoring averages $pW_D$ updates per start. A path can require extra updates only on the fraction $p(1-q)$ of starts that lose the first hit, and at most 75 extra updates there because step 0 is compulsory. Therefore

$$
W_A\le\frac{W_D+75(1-q)}{q},
\qquad
\mathbb E[W_A]-W_D
\le (W_D+75)\left(\frac{m}{k-1}-1\right)
\quad (1<k\le m).
$$

**Uniform consequence for this design.** At 5% nominal error, $k=m+1-\lfloor(m+1)/20\rfloor$. Fewer than 19 calibration successes imply dense fallback. Otherwise $\lfloor(m+1)/20\rfloor\le m/19$, so $m/(k-1)\le19/18$. Thus even averaging over random $m$, the expected attempts per solve inflate by at most a factor $19/18$, and the expected excess updates per solve are at most $(W_D+75)/18$. These are expectation bounds for the prespecified family. If $p=0$, no schedule can solve the task on this grid. Even with positive $p$, a finite evaluation may contain no successes. Neither retention nor the update bound guarantees a wall-time saving or secondary accuracy.

## Why a complete-path search is feasible here

For each path that misses at zero, encode the set of optional crossings by a 15-bit integer. Just before a selected check, the path is still live precisely when this integer is a subset of the complement of the earlier selected bits. Start with a histogram of crossing masks. For each bit in turn, add the count without that bit into each entry with the bit. By induction on processed bits the final array gives the number of paths contained in each subset. Summing live counts gives total updates and paid checks under every schedule. Repeating the transform on paths with no endpoint hit gives permanent losses, including paths that never crossed. Repeating on single-bit first hits gives the number of first-hit disagreements. A path hitting at zero pays once and never contributes another live step.

This [implementation](envelope.py) uses $O(nL + L2^L)$ time and $O(2^L)$ auxiliary space for $n$ paths and $L$ optional checks. Each extra set of prices takes another $O(2^L)$ arithmetic operations to score. The exponential dependence limits the grid size. The [censored alternative](CENSORED.md) avoids enumerating masks by solving a different worst-case objective. The [test](test_envelope.py) compares every mask with a direct simulation on synthetic paths.
