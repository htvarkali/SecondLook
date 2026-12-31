# How many paid observations can be useful?

Work in the [Brownian experiment](UPPER.md), with one failure drift $D>0$, risk $0<\alpha<1$ at every drift $\theta\le 0$ and performance measured under failure. Write $b(t)=g(t)\Phi(D\sqrt t-z)$ for the best one-look reward at time $t$ and $G=\max_{t>0} b(t)$. This maximum exists since $b$ increases initially and tends to zero. Define the largest conditional increment value

$$
C(t)=\max_{s>t} H(t,s),\qquad t\ge 0.
$$

Here $H$ is as in Appendix E. The value at zero is a bound, since the first observation must be at positive time.

## The best increment strictly decreases

**Theorem.** $C(t)$ is continuous and strictly decreasing to zero. In particular the global bound $C$ in Appendix E equals $C(0)$.

**Proof.** Put $a=D^2(1+t)$, $h=D\sqrt{s-t}$ and $Q=\sqrt\Phi$. Dividing the increment objective by $D^2$ gives

$$
J(a,h,u)=\frac{Q(u+h)^2}{a+h^2}-\frac{Q(u)^2}{a}.
$$

Fix $a_0>0$. A positive maximum exists on $a\ge a_0$, $h>0$, $u\in\mathbb R$. Positivity follows from the strict likelihood-ratio test on a nontrivial Gaussian increment. As $a$ or $h$ tends to infinity the first term tends uniformly to zero. As $h$ tends to zero the objective is at most $h/(a_0\sqrt{2\pi})$. For bounded $a,h$, the positive part tends uniformly to zero as $|u|$ tends to infinity. These compactness bounds also give continuity of the maximum at fixed $a$.

At an interior maximum the derivative in $a$ vanishes. Hence

$$
a=\frac{h^2Q(u)}{Q(u+h)-Q(u)},\qquad
J=\left(\frac{Q(u+h)-Q(u)}{h}\right)^2.
$$

This optimizing $a$ remains feasible in a neighborhood if $a>a_0$. Varying the two endpoints separately now forces the positive secant slope to equal $Q'$ at both endpoints. But $Q'=\phi/(2\sqrt\Phi)$ is strictly unimodal by the calculation of $K$ in Appendix E. Equal endpoint derivatives would make every interior derivative larger than that common value, contradicting the secant identity. Thus **every** maximum on the tail occurs at $a_0$. Since the maximum at each fixed larger $a$ is attained, its value is strictly smaller. Finally $C(t)\le g(t)\to0$. $\square$

**Optimal first times.** Fix any $t_*$ with $b(t_*)=G$. Among policies starting at this time, a strict improvement over $G$ is possible if and only if $C(t_*)>G$. In that case the [two-look band](LOWER.md) has positive derivative and controls every passing drift because rejection is increasing in both independent signals. In the other direction every later increment is bounded by $C(t_*)$. Thus Appendix E gives

$$
B_F\le b(t)+C(t)(\mathbb E_F L-1)
$$

for any fixed first time $t$. When $C(t_*)\le G$, no first time $t\ge t_*$ can improve on $G$, even with unboundedly many visits. This criterion alone leaves earlier starts open.

## A finite window for an improvement

If $C(0)\le G$ there is no gain at any first time. Otherwise let $t_c$ be the unique solution of $C(t_c)=G$. Only first times in $(0,t_c)$ can improve. Define

$$
d(t)=2\pi\left(\frac{G}{Dg(t)}\right)^2,\qquad
A_{\rm edge}(t)=\sum_{j\ge0}[C(t+j d(t))-G]_+ .
$$

This sum is finite. The total-variation bound in Appendix E gives $H(u,v)\le g(t)D\sqrt{v-u}/\sqrt{2\pi}$ for $v>u\ge t$. On any sequence of purchased times, edges with $H(u,v)>G$ therefore have width exceeding $d(t)$. The first such edge starts no earlier than $t$, the next no earlier than $t+d(t)$, and so on. Summing the conditional increases of the Appendix E potential, subtracting $G$ for each extra visit and dropping negative bounds yields

$$
B_F-G\mathbb E_F L\le b(t)-G+A_{\rm edge}(t).
$$

Thus $b(t)+A_{\rm edge}(t)\le G$ throughout this window suffices for equality. This bound counts only potentially profitable edges and does not limit how many visits a policy may request.

## Reduction to at most two visits

Assume $C(0)>G$ and extend $H(t,t)=0$ by continuity. Set

$$
B=\max_{0\le t\le s\le t_c} H(t,s).
$$

The interior argument above applies also on this triangle. The maximum lies on $t=0$ or $s=t_c$, reducing $B$ to two one-dimensional searches.

**Theorem.** If $B+C(0)-G\le G$, the question of a strict improvement over $G$ reduces exactly to at most two observations. For each fixed $0<t<t_c$ the largest constrained surplus $B_F-G\mathbb E_F L$ equals

$$
\min_{\lambda\ge0}\{\lambda\alpha+
\mathbb E_F U_t(\lambda M_t)-G\},
$$

where $M_t=dP_t/dF_t$ uses the boundary pass $P$ and

$$
U_t(c)=\max\left\{(g(t)-c)_+,\
\sup_{s\ge t_c}\left[\mathbb E_F(g(s)-cR)_+-G\right]\right\}.
$$

Here $R=M_s/M_t$ is the likelihood ratio of a fresh increment. The second time may depend on the first observation. The theorem concerns surplus at the reference price $G$. It need not compute the optimal price when a gain exists.

**Proof.** After a visit, penalize rejection by $c=\lambda M_t$ and subtract $G$ per subsequent visit under failure. Stopping immediately is worth $V_t(c)=(g(t)-c)_+$. At $t\ge t_c$, Appendix E and monotonicity imply no expected gain from another paid visit at any state. At earlier times the optimal penalized value with finitely many remaining visits is at most $V_t(c)+C(0)-G$. Indeed, suppose this holds after one fewer remaining visit. A next visit at $s\le t_c$ has incremental value bounded by $B+C(0)-G-G\le0$. At $s>t_c$ there is no further option value, and the increment is at most $C(0)-G$. Immediate stopping starts the induction. Thus the displayed $U_t$ is exact for every positive remaining visit budget. Truncation by completion extends the upper bound to all finite mean visit counts.

It remains to show that penalizing just the boundary pass preserves all risk constraints. The supremum can be taken on $[t_c,1/G-1]$ since later choices cannot pay, and $g(t_c)\ge C(t_c)=G$. Continuity gives a measurable maximizer, for instance the earliest maximizing time with ties favoring immediate stopping. As a supremum of affine returns over decision rules, $U_t$ is convex, nonincreasing and 1-Lipschitz. For any maximizing decision rule at state $c$, its conditional boundary rejection probability $q(c)$ gives a supporting slope $-q(c)$. Thus $q(c)$ is nonincreasing and equals $-U_t'(c)$ wherever this derivative exists.

The dual objective tends to infinity as $\lambda\to\infty$ and has right derivative $\alpha-1$ at zero because immediate rejection is optimal for all sufficiently small $c$. At positive $\lambda$ the random variable $\lambda M_t$ has a density, so the exceptional nondifferentiability points have zero probability. Differentiating under the expectation using $\mathbb E_F M_t=1$ gives derivative $\alpha-\mathbb E_P q(\lambda M_t)$. A minimizing multiplier is therefore positive and the maximizing rule has boundary size exactly $\alpha$.

Conditional on the first signal, any second decision rejects on an upper tail of the independent increment. Under $\theta\le0$ its probability is bounded by the corresponding boundary probability. Moreover $q(\lambda M_t)$ is nondecreasing in the first signal because $M_t$ decreases in that signal. Stochastic order at the first observation now gives size at most $\alpha$ for every passing drift. This rule attains the dual bound with the penalty canceled by $\lambda\alpha$. $\square$

## Exact finite depth at every positive price

The two-visit condition is unnecessary for a finite bound. Fix a price $0<p<1$ per visit, in units of the full panel. Here $p$ denotes price throughout this section. Define

$$
T_p=1/p-1,\qquad m=\left\lceil\frac{D^2}{2\pi p^2}\right\rceil .
$$

**Theorem.** In the continuous experiment the supremum of $B_F-p\mathbb E_F L$ is unchanged if the policy is allowed at most $m$ observations, including the first. This conclusion holds with the cap at every passing drift. It gives a finite-depth optimization over continuous times and likelihood states, with no discretization of the allowable visits.

**Proof.** With a visit at $t$ already paid for, let $V_n(t,c)$ be the optimal penalized value with at most $n$ further visits. For a fresh increment to $s$, denote its boundary-to-failure likelihood ratio by $R_{ts}$. Under failure it has the law of $\exp(hZ-h^2/2)$ with $Z$ standard normal and $h=D\sqrt{s-t}$. The recursion is

$$
\begin{aligned}
V_0(t,c)&=(g(t)-c)_+,\\
V_n(t,c)&=\max\left\{V_0(t,c),\
\sup_{s>t}\left[\mathbb E_F V_{n-1}(s,cR_{ts})-p\right]\right\}.
\end{aligned}
$$

The value is nondecreasing in $n$, nonincreasing in $t$, convex and nonincreasing in $c$, 1-Lipschitz in $c$, and between zero and $g(t)$. Indeed each policy has value equal to its expected failure reward less subsequent prices and $c$ times its boundary rejection probability. It can be shifted to an earlier start with the same increments, preserving probabilities and weakly increasing rewards.

For finite $n$ these values are continuous and a maximizing rule can be chosen measurably. Inductively take the maximum over $t\le s\le\max(t,T_p)$. Beyond $T_p$ a further visit returns at most zero net. At $s=t$ the continuation is strictly dominated by $V_{n-1}(t,c)$, achievable by using fewer visits. The compact maximum, with the two endpoints varying continuously, is continuous by bounded convergence and can be taken at the earliest maximizer. Resolve ties in favor of stopping. These arguments justify the recursion and attainment by induction, even when the original policies can use private coins.

For $0\le r\le1$, convexity gives

$$
V_{n-1}(s,cr)-V_{n-1}(s,c)\le (1-r)g(s).
$$

For $r>1$ the left side is nonpositive. Thus, by monotonicity in time,

$$
\begin{aligned}
\mathbb E_F V_{n-1}(s,cR_{ts})-V_{n-1}(t,c)
&\le g(s)\mathbb E_F(1-R_{ts})_+\\
&=g(s)[2\Phi(h/2)-1]\\
&<g(s)h/\sqrt{2\pi}.
\end{aligned}
$$

Any maximizing next visit must pay at least $p$ out of this increase, because $V_{n-1}(t,c)$ is an available alternative. Consequently every such jump must satisfy

$$
g(t)-g(s)=(s-t)g(t)g(s)>\frac{2\pi p^2}{D^2}.
$$

The entire observed fraction is less than one. Hence even a maximizing policy with an arbitrarily large finite budget uses fewer than $D^2/(2\pi p^2)$ additional visits on every path. In particular $V_n=V_{m-1}$ for all $n\ge m-1$. Truncating a finite-mean policy by completion shows that allowing unbounded visit counts cannot raise the value.

The multiplier argument for two visits extends to this recursion. At each state the negative of the maximizing rule's conditional boundary rejection probability is a supporting slope in $c$. Hence that probability decreases weakly in $c$, including at ties. Given the state, the chosen time is fixed. Under any passing drift, the next ratio $R_{ts}$ is stochastically at least as large as under the boundary drift. This follows from its expression $\exp(-D[W(s)-W(t)]+D^2(s-t)/2)$ in terms of the observed Brownian motion. By backward induction the passing rejection probability is bounded by the boundary probability at each state. At the first observation use the same order for $M_t$. Thus for each $t>0$ the minimizing multiplier again enforces all passing constraints and gives exact constrained surplus. $\square$

**Decision rule for the optimal price.** Write $A_\alpha(D)$ for the [all-length limit](LIMIT.md). Then $A_\alpha(D)>p$ exactly when

$$
\max_{0\le t\le T_p}\ \min_{0\le\lambda\le1/\alpha}
\left\{\lambda\alpha+\mathbb E_F V_{m-1}(t,\lambda M_t)-p\right\}>0 .
$$

The multiplier range suffices since the choice zero yields at most $1-p$, and later first times cannot return a positive surplus. At $t=0$ use $M_0=1$ for the continuous extension only. Continuity of the compact minimum follows from bounded convergence. A positive value at zero therefore gives a positive value at an admissible first time. The test covers earlier starts that the optimal-first-time criterion left open. Finite depth does not imply inexpensive numerical evaluation or an exact elementary formula for the price.

**Extension to a nonlinear reward.** Replace the gross reward at rejection by a continuous nonnegative nonincreasing function $b_0(t)$ with $b_0(t)\le K/(1+t)$ for a finite $K>0$. Keep the same constant price $p>0$ per visit. At times where $b_0(t)\le p$, another visit cannot help. The time shift, convexity and likelihood-ratio comparison for $V_n$ still apply. Any useful move now requires

$$
p\le b_0(s)[2\Phi(h/2)-1]<\frac{KD\sqrt{s-t}}{(1+s)\sqrt{2\pi}} .
$$

Hence the inspected fraction increases by more than $2\pi p^2/(KD)^2$ at each useful visit. The depth bound becomes $\lceil (KD)^2/(2\pi p^2)\rceil$, taking at least one observation. At a first time with zero reward one simply completes. This extension allows a deterministic discount on the final rejection. History-dependent assembly costs, time-varying observation prices and the strict monotonicity claim for $C(t)$ lie outside it.
