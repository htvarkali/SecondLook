# Sharp price envelope with a known group

How much could the group in [Appendix F](LOWER.md) help if it concentrated errors as well as possible? We answer this for a specific information class. A group is fixed in advance and counted in full in the first read along with a uniform prefix of its complement. The first residual length is fixed before seeing the group count. The group supplies only that count. The remaining observations are nested uniform prefixes of that same complement. After observing the group count, risk must hold for each passing complement total. There is one failing total and one group count on failure. A conditional optimum for the designated failing group count can be implemented by completing whenever a different group count is observed. The objective in this section conditions on failure. The pass constraint remains in force. Costs are linear in the fraction inspected and each visit costs the same amount. No charge for learning the group is included.

Write $A(D)$ for the Gaussian adaptive price in units of a full panel at standardized shortfall $D$, with a fixed cap $\alpha$ for every passing drift. Define $G(D)=G_\alpha(D)$ for one look. The local panel limit is justified in [Appendix G](LIMIT.md). Use $V=G$ for a single look and $V=A$ for any adaptive policy. Policies always pay for at least one look. Neither class includes a free label-dependent choice of whether to look.

## Optimal group composition

**Theorem.** Fix the limiting correct fraction $0<p<1$ at the threshold and let $a=\max(p,1-p)$. For complement fraction $m\in(0,1]$ the supremum over feasible complement compositions of the limiting critical price is
$$
S_V(m)=
\begin{cases}
m,&0<m\le a,\\
m V\left(D\sqrt{m(1-a)/(m-a)}\right),&a<m\le1 .
\end{cases}
$$
The supremum over $m$ equals $\max\{a,V(D)\}$. Each supremum is over local limits taken at fixed interior complement correct fraction $q$. Endpoint values may require a sequence of increasingly concentrated error patterns.

**Proof.** Scale the residual information time $t'$ by setting $u=(D')^2 t'$. The observed process is now $D'W(u/(D')^2)$, where $W$ denotes the residual Brownian observation. Under failure its drift is one. The family of passing drifts remains the entire nonpositive half-line. Thus any choice of observation times and decisions in this clock transfers to another signal with the same probabilities of rejection and visits. Only the reward changes. At time $u$ the residual reward in original units is
$$
m\frac{(D')^2}{(D')^2+u},\qquad
(D')^2=D^2\frac{p(1-p)}{m q(1-q)} .
$$
Consequently the price at fixed composition is $m V(D')$, nondecreasing in $D'$. The price is continuous for positive signals because the displayed reward changes uniformly in $u$ when the signal changes by a small relative amount. As $D'$ grows to infinity, $G(D')$ and $A(D')$ tend to one by taking $t'=1/D'$.

Feasibility means $0\le p-mq\le1-m$. For $m\le a$ let the complement approach purity in the majority class. Then $D'$ grows without bound, yielding the first case. For $m>a$, both $mq$ and $m(1-q)$ are at most $a$, so $q(1-q)\ge a(m-a)/m^2$. Equality is approached by putting all but a vanishing fraction of the majority class in the complement. Interior approximations leave enough room in the group for the local shortfall. This proves the second case, including the empty group at $m=1$.

For $m>a$ and any $u\ge0$, set $k=u/[D^2(1-a)]$ and $\theta=(1-m)/(1-a)$. The preceding bound on $D'$ gives
$$
\frac{m(D')^2}{(D')^2+u}\le
\frac{m^2}{m+k(m-a)}
\le \theta a+(1-\theta)\frac{D^2}{D^2+u}.
$$
The middle expression is convex in $m$ on $[a,1]$, with second derivative $2(ka)^2/[m+k(m-a)]^3$. Its chord gives the second inequality. Evaluate at the random time of rejection, multiply by the rejection indicator, average, and divide by mean visits. The constant term contributes at most $\theta a$. The remaining term contributes at most $(1-\theta)V(D)$ by using the same policy in the ungrouped clock. Hence no intermediate $m$ beats both endpoints. This establishes the envelope. $\square$

## How large can the separation be?

**Corollary.** At fixed $p,\alpha$, the supremum over $D>0$ and compositions of the grouped one-look price divided by the ungrouped adaptive price is
$$
\max\{1,a/\alpha\}.
$$
The uniform procedure can ignore its observation and reject with probability $\alpha$ at a vanishing fraction. Hence $A(D)\ge G(D)\ge\alpha$. Apply the theorem with $V=G$ for the upper bound. For sufficiently small $D$, [Appendix E](UPPER.md) gives $A(D)=G(D)$. As $D$ decreases to zero, $G(D)\to\alpha$ by uniform convergence on bounded times and the bound $g(t)$ on the tail. The endpoint $m=a$ therefore approaches $a/\alpha$. The empty group realizes one at a sufficiently small fixed signal.

The same supremum holds for any fixed positive failure share $\varphi$ when the numerator uses a single look. Both single prices acquire the same factor $\varphi$. For the denominator, $C\le0.10123D^2\le\varphi G(D)$ guarantees equality with the uniform single price for all sufficiently small $D$, regardless of the pass mixture. No such extension of the adaptive composition formula is assumed when passes affect visit costs.

At $p=0.9$ and one percent risk the ratio can approach 90. That limiting example places almost all mistakes in the inspected group and takes the standardized shortfall toward zero. It bounds the value of access to information. It offers no estimate of how accurately an earlier model will rank a future checkpoint or how quickly that information pays for itself.
