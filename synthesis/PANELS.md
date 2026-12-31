# Uniform panels

Consider $N\ge2$ binary outcomes in uniform random order. A panel passes if its total number $K$ of correct answers is at least $T$, with $1\le T\le N$. An early rejection has probability at most $\alpha\in(0,1)$ at each passing count, including counts absent from the population. A fraction $\varphi>0$ of panels fail. Their counts have conditional law $w$. A look at length $n$ reveals the first $n$ bits, with sum $X_n$. The grid is $1\le n_1<\cdots<n_d<N$. Correct rejection earns $g_i=g(n_i)$, equal to $1-n_i/N$ for **linear savings**. A screen can instead complete the evaluation for zero further reward.

We use the [break-even accounting](PRICE.md). Every screen pays for a first look fixed in advance. If the first look is randomized, the risk cap must hold conditional on its choice. A committed list pays its remaining charges on a wrong rejection. For adaptive upper bounds we charge only visited looks. Let $\pi_i$ be the largest conditional power on failures at a single look $i$, and $Q_i$ the cumulative probability of rejection by $i$ on failures. Simulating the screen through $i$ from the observed prefix gives $Q_i\le\pi_i$. The one-look critical price is $G=\varphi G_f$, where $G_f=\max_i g_i\pi_i>0$. The **factor** divides the adaptive critical price by $G$.

Under $K$, the mass at $x$ is $\binom{K}{x}\binom{N-K}{n-x}/\binom Nn$. Conditional on $x$, all prefix orders are equally likely. For $k<T$ the ratio of the masses under $k$ and $T$ decreases with $x$ on their common support, by taking successive ratios. Any failure-only counts are at the low end. Thus filling a lower tail up to size $\alpha$ at $T$, with randomization at the boundary, maximizes power simultaneously at all $k<T$. Coupling through a uniform permutation shows that $X_n$ increases stochastically with $K$, so the test meets every passing cap. In particular $\pi_i\ge\alpha$.

## A large-panel curve for a single look

**Proposition 5.** Fix $0<\alpha<1$. Suppose $T/N\to p\in(0,1)$ and there is one failing count $k$ with $(T-k)/\sqrt{Np(1-p)}\to D>0$. For linear savings over all lengths,
$$
\begin{aligned}
G_f\to G_\alpha(D)
&=\max_{0<x<1} x\,\Phi\left(D\sqrt{(1-x)/x}-z_\alpha\right)\\
&=\max_{u>-z_\alpha}\frac{\Phi(u)}{1+((z_\alpha+u)/D)^2}.
\end{aligned}
$$
Here $x$ is the unseen fraction, $\Phi$ the standard normal distribution function and $z_\alpha=\Phi^{-1}(1-\alpha)$. For a fixed grid of interior fractions restrict the first maximum to that grid.

**Proof.** Along any sequence with $1-n/N\to x\in(0,1)$, the count under $K$ has mean $nK/N$ and variance $n(K/N)(1-K/N)(N-n)/(N-1)$. For $K=T,k$ the standardized count tends to a standard normal. Indeed, Stirling expansion of the three binomial coefficients gives mass $(1+o(1))\exp(-z^2/2)/\sqrt{2\pi V}$ uniformly for bounded standardized deviations $z$, with $V$ the variance. The second moment controls the remaining tails. The two standard deviations are asymptotically equal and the standardized mean difference tends to $D\sqrt{(1-x)/x}$. The level-$\alpha$ lower tail therefore has the stated limiting power.

At $x=0$ the saving tends to zero. At $x=1$ we have $n=o(N)$. Conditional on any common past, the next-bit probabilities differ by $O(N^{-1/2})$ and stay bounded away from zero and one. Under $T$ the squared one-step likelihood ratio has conditional mean at most $1+C/N$, for a constant $C$. Iteration bounds the second moment of the full ratio by $(1+C/N)^n\to1$. Its mean is one, so the two laws approach each other in total variation and power tends to $\alpha$. The interior curve exceeds $\alpha$ near one, since its first gain is of order $\sqrt{1-x}$. Taking subsequences of maximizing lengths and approximating each interior fraction by the grid of all lengths proves convergence. Substitute $u=D\sqrt{(1-x)/x}-z_\alpha$ for the second expression. $\square$

With access to all lengths at $\alpha=1\%$, the choice $u=1$ gives a sufficient asymptotic price threshold of $0.84\,\varphi/(1+(3.33/D)^2)$ in units of one full evaluation.

## The committed bound is attainable in the limit

**Proposition 6.** Fix $p\in(0,1)$, $0<a<b\le1$ and a profile $a=x_1<\cdots<x_m=b$, $m\ge2$. Set $\varphi=b$ and $\alpha=a/b$. There are panels with $T/N\to p$ and committed screens for which $bQ_i$ and $b\pi_i$ both tend to $x_i$ at every look. With freely chosen savings this realizes the committed supremum of Theorem 3 as a limit.

**Proof.** Write $v_i=(x_i-a)/(b-a)$. For $0<\delta<1$, place look $i$ at fraction $\frac12\delta^{2(m-i)}$ of the panel. Failing type $j=2,\ldots,m$ has weight $v_j-v_{j-1}$ and shortfall $\delta^{-(m-j)-1/2}\sqrt{Np(1-p)}$, up to rounding. First let $N\to\infty$. As in Proposition 5 the limiting standardized separation at look $i$ is a multiple of $\delta^{j-i-1/2}$ with multiplier bounded above and away from zero. As $\delta\to0$ this diverges for $i\ge j$ and vanishes for $i<j$. Consequently $\pi_i\to v_i+\alpha(1-v_i)$.

After paying for the first look, reject with probability $\alpha-\eta$ for $0<\eta<\alpha$. At subsequent looks reject if the count standardized under $T$ is below $-\delta^{-1/4}$. The extra risk is at most $m\Phi(-\delta^{-1/4})+o(1)$, below $\eta$ for small $\delta$ and sufficiently large $N$. Conditional on surviving the coin, type $j$ is first rejected at $j$ with probability tending to one. Letting $\eta\to0$ last gives the same limit for $Q_i$.

Choose $g_i=1/(b\pi_i)$ so $G=1$. Then the reward at $i$ tends to $1-x_{i-1}/x_i$ with $x_0=0$, and the expected charge count there tends to $1-x_{i-1}$. In Theorem 3 repeated profile values may be deleted, and the final value for $m>1$ may be increased to $b$ without lowering the objective. A single look already realizes the one-term optimum whenever it applies. Unused grid points may have zero reward. $\square$

## One failing count

**Flexible savings.** With one failing count and freely chosen nonincreasing savings the supremum factor is $(1+o(1))\ln(1/\alpha)$ as $\alpha\to0$. For the upper bound, put $Q_0=0$. Since $\pi_i\ge\max(\alpha,Q_i)$ and at least one look is paid, the factor is at most
$$
\sum_i\frac{Q_i-Q_{i-1}}{\max(\alpha,Q_i)}
\le\int_0^1\frac{dt}{\max(\alpha,t)}=1+\ln(1/\alpha).
$$

For the lower bound, let $L=\ln(1/\alpha)$, $m=\lceil 2L/\ln L\rceil$ and $d=\lceil L^2\rceil$. A failing panel has $m$ errors, a passing one at most $m-1$. Write $s_i=\binom{n_i}m/\binom Nm$ for the probability of observing all errors by $i$ on failure. At $x<m$ observed errors the failure likelihood relative to $m-1$ errors is at most $\binom mx/\binom{m-1}x\le m$ since the other combinatorial factor is at most one. Thus $\pi_i\le s_i+\alpha m$, and $g_i=1/(s_i+\alpha m)$ gives $G_f\le1$.

Take $N\to\infty$ for each large $L$. Use fractions $t_i=(u_i-\alpha m)^{1/m}$, with $u_i$ geometric from $u_1=\alpha m\sqrt L$ to $u_d=4^{-m}+\alpha m$. Then $s_i\to t_i^m$, $t_d=1/4$ and $t_1=L^{-1/2+o(1)}$. Reject whenever all $m$ errors have appeared. After the first look, complete immediately if fewer than $\lceil2mt_1\rceil$ errors have appeared.

The positions of the $m$ errors converge after scaling to independent uniforms. The limiting first count on failure is binomial with mean $mt_1$. By a binomial tail bound the probability of continuing is at most $\exp(-cmt_1)$ for an absolute $c>0$, also on any pass by coupling. Hence the mean number of paid looks tends to one. Given all errors visible by $i$, the limiting first count has mean $mt_1/t_i\ge4mt_1$ and is again binomial. The probability of missing the gate is then $o(1)$ uniformly in $i$. Thus $Q_i\ge(1-o(1))s_i$ in the successive limits. Summation by parts with decreasing savings bounds the conditional reward below by $(1-o(1))\sum_i g_i(s_i-s_{i-1})$, with $s_0=0$. The sum tends for each $L$ to
$$
1-L^{-1/2}+(d-1)\left[1-(u_1/u_d)^{1/(d-1)}\right]\sim L,
$$
since $\ln(u_d/u_1)\sim L$. Choosing a sufficiently large finite $N$ at each $L$ proves the claim. $\square$

**Finite example with flexible savings.** For $\varphi=1$, $N=16$, $T=15$, $k=14$, lengths $1,2,4$, savings $500,5000/51,2500/129$ and $\alpha=1/1000$, the critical prices are one for committed screens and $2585000/1508053$ for adaptive screens. The [rational linear program](price/price.py) fixes the first look and optimizes over later jumps with a separate risk constraint at each passing count. Pooling risk across different first looks changes both answers.

**Finite example with linear savings.** Take $\varphi=1$, $N=9$, $T=2$, $k=1$ and $\alpha=1/100$. With $s\ge2$ items unseen, the probability of seeing no correct answer under $T$ is $s(s-1)/72>\alpha$. Randomizing on that event gives the optimal single reward $8\alpha s/[9(s-1)]$. At $s=1$ the optimum is $1/81+4\alpha/9$. Hence $G=4/225$. Look at seven items. If any is correct, complete. Otherwise reject with probability $9/25$, and in the remaining cases look at eight and reject only if all eight are wrong. The risk is at most $(9/25)/36=\alpha$. The two rewards are $4/225$ and $16/2025$, with $1+(2/9)(16/25)=257/225$ mean looks. This achieves a factor of $325/257$.

**Proposition 7.** Let savings be linear, $T\ge4$ fixed, $k=T-1$, $\alpha=T/N^2$ and $N\to\infty$. A two-look adaptive screen attains at least $2-1/T-o(1)$ times the best single critical price over all lengths. The supremum factor for one failing count is therefore at least two.

**Proof.** Let $m$ be the largest number unseen with $\binom mT/\binom NT\le\alpha$. Then $m/N\sim\alpha^{1/T}\to0$ and $m\to\infty$. At $m$ unseen, reject if no correct item has appeared. If between one and $T-2$ have appeared, look again with one unseen and reject if exactly $T-2$ have appeared. Otherwise complete. The first rejection has risk at most $\alpha$ by coupling. The second is impossible on a pass. The second look requires that at least one of the $k$ marked correct items is still unseen on failure, with probability at most $km/N$. The chance of reaching it on any passing panel is bounded by the same quantity by coupling the event $X_{N-m}\le T-2$.

The conditional first reward is asymptotic to $(m/N)^T\sim\alpha$. On failure the last item is correct with probability $k/N$. Given that event, the chance all remaining correct items fell in the last $m$ positions is $o(1)$, and otherwise the second rejection occurs. Its reward is thus $(1-o(1))k/N^2$ conditional on failure. The mean number of paid looks tends to one.

At a single look with $s$ unseen, suppose $j$ correct items are unseen under failure. To observe the same prefix count under $T$, there must be $j+1$ unseen correct items. If $j<s$, the saving times the likelihood ratio is
$$
\frac{s}{N}\frac{\Pr_k(X_{N-s}=k-j)}{\Pr_T(X_{N-s}=k-j)}
=\frac{j+1}{T}\frac{s}{s-j}\frac{N-T+1}{N}.
$$
At $s=1$ the free event $j=1$ contributes $k/N^2$, and randomization on $j=0$ adds $\alpha(N-T+1)/(TN)$. This totals $(T-k/N)/N^2$. Fix an integer $J>k$. For $2\le s\le J$, the displayed ratio for $j\le1$ is at most $4/T\le1$, while all $j\ge2$ together have probability $O_J(N^{-2})$ and earn $O_J(N^{-3})$, including any free event. For $s>J$ the ratio is at most $J/(J-k)$. Taking $N\to\infty$ and then $J\to\infty$ gives $G_f\sim T/N^2$. Dividing the two-look value by $\varphi G_f$ proves the result. $\square$

The argument gives a lower bound on the supremum. Whether two is sharp remains open here.

## Mixtures of failing counts

**Theorem 8.** With linear savings the factor is at most $1+\ln(N-1)$ for every panel, mixture and cap. For suitable mixtures and caps it is at least $(1/2-o(1))\ln N$ against the best single look over all lengths.

**Upper bound.** At least one look is paid. By summation by parts and $Q_i\le\pi_i$, the conditional reward on failures is at most
$$
\sum_{i<d}(g_i-g_{i+1})\pi_i+g_d\pi_d
\le G_f\left[1+\sum_{i<d}(1-g_{i+1}/g_i)\right]
\le G_f[1+\ln(g_1/g_d)].
$$
Linear savings give $g_1/g_d\le N-1$. $\square$

**Lower bound.** Put $m=\lfloor N/4\rfloor$ and $T=N-m+1$, so a passing panel has at most $m-1$ errors. Fix $h>0$ and $0<\beta<1/2$. Let
$$
y_i=\tfrac14\exp(-h(i-1)),\qquad s_i=y_i\exp(-h/2),
$$
and let $d$ be the largest index with $y_d\ge m^{-1/2+\beta}$. Look $i$ leaves fraction $s_i$ unseen up to rounding. Type zero has $m$ errors and conditional weight $1-q$ for $q=1/\ln^2 m$. For $1\le j\le d$, type $j$ has $M_j=m+e_j$ errors, with $e_j=\lceil my_j/(1-y_j)\rceil$, and weight $q(v_j-v_{j-1})$ where $v_0=0$ and $v_i=\exp(-h(d-i))$ for $i\ge1$. Thus $s_iv_i=s_d$. Choose $0<\alpha\le4^{-m}\exp(-\sqrt m)$.

**Screen.** Reject as soon as at least $m$ errors are visible, which is impossible on a pass. After the first look continue only if at least $m(1-s_1)+my_d/4$ errors have appeared. Each of the following bounds has error probability at most $\varepsilon=O(\exp(-cm^{2\beta}))$, with $c>0$ depending only on $h$. Indeed, the unseen count is the number of marked positions in a sample of $M_j$ positions drawn without replacement, marking the unseen slots. Deviations of order $my_d$ have the stated bound by Hoeffding's inequality since $M_j\le2m$. Rounding lengths changes means by at most one.

* Type $j\ge1$ has shown at least $m$ errors by look $j$. The mean number unseen is at most $e_j\exp(-h/2)+1$, below $e_j$ by order at least $my_d$.
* At any single length with unseen fraction $z\ge y_j\exp(h/2)$, type $j\ge1$ has shown fewer than $m$ errors with probability at least $1-\varepsilon$. The mean unseen exceeds $e_j$ by at least a positive constant times $my_d$ for large $m$.
* Type zero and every pass fall below the continuation threshold at the first look. Each type $j\ge1$ clears it. The respective mean gaps are at least $my_d/4-1$ and $my_d/2-1$.

**Single looks.** On $x<m$ observed errors, the likelihood ratio of any failing type with $M$ errors to a pass with $m-1$ is at most $\binom Mx/\binom{m-1}x\le2^M\le4^m$. Hence power exceeds the probability of observing at least $m$ errors by at most $\exp(-\sqrt m)$. Type zero contributes at most $z(1-z)^m\le1/(\exp(1)m)$ to the reward from that event.

Set $s_0=1$. If $s_i\le z\le s_{i-1}$, the contribution from the positive-index types is at most $zq(v_i+\varepsilon)$, since every type $j>i$ has $z\ge y_j\exp(h/2)$. For $i\ge2$ this is bounded by $q\exp(h)s_d+q\varepsilon$. For $i=1$ the same bound holds because all types with positive index are below threshold except with probability $\varepsilon$ when $z\ge\exp(h)s_1$. For $z<s_d$ the trivial bound is $qs_d$. All error terms and the type-zero contribution are $o(qs_d)$. Thus $G_f\le(1+o(1))q\exp(h)s_d$ over all lengths.

**Value.** With probability at least $1-2\varepsilon$ a type $j\ge1$ is rejected by look $j$. An earlier rejection only increases the saving. The grid rounding error is negligible relative to $s_d$. The conditional reward is therefore at least
$$
(1-o(1))q\sum_{j=1}^d(v_j-v_{j-1})s_j
=(1-o(1))qs_d[1+(d-1)(1-\exp(-h))].
$$
The mean number of looks is bounded by $1+(d-1)(q+\varepsilon)\to1$ for any failure share. The factor is at least $(1-o(1))\exp(-h)[1+(d-1)(1-\exp(-h))]$, where $d=(1/2-\beta)(\ln m)/h+O(1)$. Take $N\to\infty$ followed by $h,\beta\to0$. A diagonal choice gives the asserted lower bound. $\square$

The construction uses a cap that decreases exponentially in the panel size. At a fixed cap the earlier $1+\ln(1/\alpha)$ upper bound holds for mixtures as well, since it used only $Q_i\le\pi_i$ and $\pi_i\ge\alpha$.

## When the factor tends to one

**Proposition 9.** Fix $\alpha$, a grid of observed fractions $0<t_1<\cdots<t_d<1$ and linear savings. Let $T/N\to p\in(0,1)$. Write $m_{\varepsilon,N}$ for the conditional mass of failing counts with
$$
\varepsilon\sqrt N\le T-K\le \sqrt N/\varepsilon.
$$
If $\limsup_{N\to\infty}m_{\varepsilon,N}=0$ for each $0<\varepsilon<1$, the factor tends to one. This holds, for instance, for finitely many fixed rates strictly below $p$ or rates obtained by discretizing a fixed bounded density below $p$ with nonvanishing total failure mass.

**Proof.** Let $c_N$ be the conditional mass with shortfall above the window and $m_N=m_{\varepsilon,N}$. At the last look, the power on any count below the window in shortfall is bounded by $\alpha+\tau_{\varepsilon,N}$, with $\lim_{\varepsilon\to0}\limsup_N\tau_{\varepsilon,N}=0$. This follows by stochastic order and the normal approximation in Proposition 5 at the window edge. At the first look the same randomized lower-tail test has power at least $1-\eta_{\varepsilon,N}$ above the window and at least $\alpha$ elsewhere, with $\eta$ vanishing in the same successive limits. Consequently the greatest possible conditional reward, even with free looks, and the single-look value satisfy
$$
\begin{aligned}
\text{free reward}&\le g_1[c_N+m_N+(1-c_N-m_N)(\alpha+\tau_{\varepsilon,N})],\\
G_f&\ge g_1[c_N(1-\eta_{\varepsilon,N})+(1-c_N)\alpha].
\end{aligned}
$$
Use $Q_d\le\pi_d$ for the first inequality. The difference is at most $g_1(m_N+\tau_{\varepsilon,N}+\eta_{\varepsilon,N})$, and $G_f\ge g_1\alpha$. Divide and take the successive limits. $\square$

**Numerical check inside the window.** The [normal approximation](price/price.py) with one failing level, $\varphi=1$, $D=0.36$ and $\alpha=0.01$ returns a factor of $1.000$ on a 36-look grid. The code reports one when the estimated optimal net saving at $G$ is at most $0.0002G$. The quadrature and optimization have no certified error bound. Allowing a lottery over first looks with pooled risk gives about $1.272$ in the same calculation. This comparison illustrates the dependence on the risk convention. The [fixed-risk analysis](boundary/UPPER.md) establishes equality on two ranges and a [strict separation](boundary/LOWER.md) at $D=0.38$. The grid calculation at $D=0.36$ remains inconclusive.

## Certificates for recorded panels

We treat each archived full check as one equally weighted draw and randomize the order within its panel. The twelve laws come from two tasks in each of six study and model combinations. Use $N=6000$, $T=486$ or $117$ according to task, lengths $512,1024,\ldots,5632$, linear savings and $\alpha=0.01$. The bound concerns these fixed histograms of final counts. It makes no assumption that the checks are independent or that their frequencies predict new training runs.

**Dual recursion.** At length $n$ and count $x$ write $P_n(x)=\Pr(X_n=x)$, $F_n(x)=\Pr(K<T,X_n=x)$ and $H_n(x)=\Pr_T(X_n=x)$. The first two include the population weights, while the third conditions on the boundary passing count. Drop all risk constraints except the one at $T$ and penalize a rejection under $T$ by a multiplier $\lambda\ge0$. For $m>n$, define
$$
B_{nm}(x,y)=\Pr(X_n=x\mid X_m=y)=
\frac{\binom nx\binom{m-n}{y-x}}{\binom my}.
$$
This bridge is independent of the total $K$. Given the prefix count, the order of the prefix is uniform and independent of the future under all laws. Hence a history-dependent policy cannot improve on the best continuation conditional on that count. In particular the fraction of paths reaching a prefix, averaged over its orders and private randomization, is common to all possible totals given its count.

Let $U_n(x)$ be the optimal penalized continuation value weighted by the respective unconditional prefix masses, with the present look already paid for. Completing earns zero. For a common price $r$ the backward recursion is
$$
U_n(x)=\max\left\{0,\ g(n)F_n(x)-\lambda H_n(x),\
\max_{m>n}\left[\sum_y B_{nm}(x,y)U_m(y)-rP_n(x)\right]\right\}.
$$
Omit the jump term at the last length. In a jump, each later contribution at $y$ is split among the earlier $x$ by the bridge, and the next look is charged even on passing panels. This proves the recursion by backward induction, also for laws assigning zero population mass to some prefixes. States $x\ge T$ have zero value since failure is impossible. Adding back the allowed penalty and paying the initial charge bounds the net saving of every admissible screen by
$$
\lambda\alpha+\max_n\sum_x U_n(x)-r.
$$
A negative value for one multiplier rules out a profit at that price. Optimality of the multiplier is unnecessary.

**Integer check.** The [verifier](price/certify.py) reconstructs all twelve count histograms from full evaluations and checks the [stored witnesses](price/certificate.json). In units of $1/Q$ with $Q=10^9$ it encloses every hypergeometric probability by integer floor and ceiling from exact binomial coefficients. For the lower bound, spend the cap on the rounded-up boundary masses from small counts upward, randomizing on the last atom. This test is feasible at all passing counts. Round its failure earnings down and maximize over first lengths to obtain $A/Q\le G$.

For each histogram set $r=\lfloor1011A/1000\rfloor/Q$. A stored integer divided by $10^6$ specifies $\lambda$. Round rewards and bridge contributions up, charges and penalties down, and the allowance $\lambda\alpha$ up. The recursion preserves an upper bound since all $U_n$ are nonnegative. The verifier checks $\sum_x \hat U_n(x)\le2Q$ for the stored integers $\hat U_n$ representing the rounded values times $Q$ before each future use, so the integer matrix products are at most $2Q^2$ and fit signed 64-bit arithmetic. The twelve upper bounds are strictly negative. Hence each factor is at most $1011/1000$. This limits the possible increase in break-even price on the stated grid. It does not bound elapsed-time improvements at a lower price or the value of information beyond the prefix bits.


## One launch per chunk

We repeated the comparison for the model in Proposition A.1, with $t(h)=h/N+r$. At one look let $s$ be the unconditional probability of correct rejection for an admissible lower-tail test. The critical launch cost of that test is $(1-n/N)s/(1-s)$. Using the rounded lower bound on $s$ gives a certified lower bound on $C_1$ by monotonicity. The [affine verifier](price/affine.py) repeats the backward calculation for trial launch costs equal to selected multiples of this lower bound, rounded down.

Divide the net objective by $1+r$. Each charge becomes $r/(1+r)$ and the correct-stop reward at $n$ becomes $1-n/[N(1+r)]$. The same integer upper rounding remains valid. A multiplier may be selected separately for each initial length because the error cap must hold conditional on that length. The [stored witnesses](price/affine_certificate.json) certify factors at most 1.011 for eight distributions, 1.020 for three others and 1.030 for the remaining one. The search used a discrete set of trial factors. They are upper bounds, with no lower bound above one implied by the choice of grid.
