# Linear image prices at vanishing risk

Draft for independent assessment. Use the [uniform prefix model](SPENDING.md) with one common rule for a distribution of failing counts. Rejection at $n_i$ earns the remaining image fraction $g_i=1-n_i/N$, and completion earns zero. Intermediate decisions have no overhead. Let $H$ be the best sequential gain at risk $\alpha$ and $M$ the best one-look gain allowing a pre-observation lottery over the same $d$ grid lengths with **average** risk at most $\alpha$ at each passing count. Write $R_d(\alpha)$ for the supremum of $H/M$ over panels, targets, $d$ distinct positive proper lengths and failure mixtures.

**Claim.** As $\alpha\downarrow0$ the flexible-price bound becomes asymptotically sharp even for these linear prices and the shared one-look budget. In fact
$$
\lim_{\alpha\downarrow0}\inf_{d\ge2}\frac{R_d(\alpha)}{B_d(\alpha)}=1,\qquad
B_d(\alpha)=1+(d-1)(1-\alpha^{1/(d-1)}).
$$
In particular $R_d(\alpha)\to d$ at fixed $d$, and $\sup_d R_d(\alpha)\sim\log(1/\alpha)$. This allows the panel to grow as needed for each risk and grid size. It gives no rate at a fixed panel size and is consistent with a [strict gap at fixed risk and fixed $d\ge3$](LINEAR.md).

**Upper bound.** The best separately valid single look is feasible for $M$. Thus [the finite-grid bound](SPENDING.md) gives $H/M\le B_d(\alpha)\le1+\log(1/\alpha)$.

## A grid of local alternatives

Fix a spacing floor $h_0>0$. Set $L=\log(1/\alpha)$ and $z=\sqrt{2L}$. First take $2\le d\le 1+\lfloor(L-\sqrt L)/h_0\rfloor$. Define
$$
h=\frac{L-\sqrt L}{d-1},\quad s_i=\tfrac12 e^{-h(i-1)},\quad t_i=1-s_i,
\quad v_i=e^{-h(d-i)},\quad w_i=v_i-v_{i-1},\quad v_0=0.
$$
Here $h\ge h_0$, $\sum_i w_i=1$ and $s_i v_i=W=\tfrac12\alpha e^{\sqrt L}$. Choose $\delta>0$ so that $r=(1+\delta)e^{-h_0/2}<1$.

At each fixed $\alpha,d$, let even $N$ grow, with $T=N/2$, $n_i=\lfloor Nt_i\rfloor$ and weight $w_j$ at
$$
k_j=T-\left\lfloor\frac{(1+\delta)z}{2}\sqrt{\frac{Ns_j}{t_j}}\right\rfloor.
$$
These are valid failures and the lengths are distinct for sufficiently large $N$. The actual rewards converge to $s_i$. The score
$$
Z_i=\frac{n_i/2-X_i}{\tfrac12\sqrt{Nt_i s_i}}
$$
converges in law to a normal of variance one. Its limiting mean is zero at $T$ and at type $j$ it is
$$
\mu_{ij}=(1+\delta)z\sqrt{\frac{t_i/s_i}{t_j/s_j}} .
$$
Only marginal limits are used.

**Verification of the limit.** For $u=k/N\to1/2$, put $n=n_i$, $m=N-n$. The hypergeometric mass at $x$ equals the product of binomial masses with parameters $(n,u)$ at $x$ and $(m,u)$ at $k-x$, divided by the $(N,u)$ mass at $k$. For $\ell$ proportional to $N$ and $|b-\ell u|\le C\sqrt N$, Stirling's formula gives
$$
\Pr(\mathrm{Bin}(\ell,u)=b)=
\frac{1+o(1)}{\sqrt{2\pi\ell u(1-u)}}
\exp\!\left[-\frac{(b-\ell u)^2}{2\ell u(1-u)}\right].
$$
The log expansion about $b/\ell=u$ has uniform remainder $O(\ell |b/\ell-u|^3)=O(N^{-1/2})$ on this range. The quotient therefore gives the normal local approximation centered at $nu$ with variance $nm u(1-u)/N$. Summing on compact standardized intervals and using the exact variance $nm u(1-u)/(N-1)$ for tightness proves the stated limit.

At target risk $a$ the most powerful test for each type rejects at high $Z_i$, randomizing the boundary. Its limiting power is the corresponding normal upper-tail power $P_{ij}(a)$ for mean $\mu_{ij}$ against zero. This follows by convergence of target quantiles and continuity of both normal laws for $0<a<1$. The endpoints follow by monotonicity and continuity of the limiting power curve. The convergence is uniform in $a\in[0,1]$ by sandwiching between successive points of a finite partition on which the continuous limit varies arbitrarily little. This justifies bounding even menus whose conditional levels depend on $N$.

## A sequential lower bound

Use a level $\alpha/d$ lower-tail test at each look, stopping at the first rejection. The union bound protects all passing counts. In the normal limit the critical score is at most $\sqrt{2\log(d/\alpha)}$ by the normal tail bound. Since $d=O_{h_0}(L)$, it is below $(1+\delta/2)z$ for large $L$. Type $j$ has mean $(1+\delta)z$ at look $j$, so it rejects by then with probability at least $1-o(1)$ uniformly over $j$ after taking the panel limit. Earlier rejection earns at least as much. Hence
$$
\liminf_{N\to\infty} H\ \ge\
(1-o(1))\sum_j w_j s_j
=(1-o(1))W[1+(d-1)(1-e^{-h})].
$$
Here and below the remaining $o(1)$ is as $L\to\infty$ with $h_0$ fixed.

## A uniform upper bound on one-look menus

At look $i$ with conditional target risk $a$, the limiting gain is bounded by $s_i\sum_j w_j P_{ij}(a)$. Types $j\le i$ contribute at most $s_i v_i=W$. For $j>i$,
$$
0\le\mu_{ij}\le (1+\delta)z e^{-h(j-i)/2}\le rz.
$$
For a normal shift $\mu$ the density ratio at score $x$ is $\exp(\mu x-\mu^2/2)$. Split the later types into two groups.

* If $h(j-i)\ge4\log L$, then $\mu_{ij}\le(1+\delta)z/L^2$. On $x\le2z$ the density ratio is at most two for large $L$. The shifted probability of $x>2z$ is at most $\alpha$. All such types together contribute at most $2a+\alpha$.
* If $0<h(j-i)<4\log L$, the total weight is at most $L^4v_i$. Choose constants $r<q<1$ and $q^2<c<1$. For $a\le\alpha^c$, on $x\le qz$ the ratio is at most $\exp(q^2 z^2/2)=\alpha^{-q^2}$. The shifted probability of $x>qz$ is at most $\alpha^{(q-r)^2}$. Thus each such power is at most $\varepsilon_L=\alpha^{c-q^2}+\alpha^{(q-r)^2}$. For $a>\alpha^c$ use power one.

Average over the menu. Since $\mathbb E a\le\alpha$, the probability of $a>\alpha^c$ is at most $\alpha^{1-c}$. The uniform convergence over levels at each fixed $\alpha,d$ now gives
$$
\limsup_{N\to\infty}M\le W[1+L^4(\varepsilon_L+\alpha^{1-c})]+3\alpha
=(1+o(1))W .
$$
Thus the one-look lottery cannot close the gap by concentrating its budget on rare lengths.

## Limits and additional lengths

For the range of $d$ constructed above, concavity of $1-e^{-x}$ gives
$$
1+(d-1)(1-e^{-h})\ge(1-1/\sqrt L)B_d(\alpha).
$$
All errors after the panel limit are uniform in this range at fixed $h_0$. If more lengths are required, use the construction with $D=1+\lfloor(L-\sqrt L)/h_0\rfloor$ and add $d-D$ consecutive lengths immediately after the first. At each fixed $\alpha,d$ these fit for sufficiently large $N$. Each extra length has the same limiting fraction and limiting power curves as the first. The uniform one-look bound therefore still holds, and the sequential rule can ignore them and still test at level $\alpha/D$ on each of the original $D$ lengths. Since $B_d(\alpha)\le1+L$, the limiting lower bound for $R_d/B_d$ in this remaining range is at least $(1-e^{-h_0})/h_0$.

Take $N$ large first at each fixed risk and number of looks, then let $\alpha\downarrow0$, then $h_0\downarrow0$. This proves the claim. The construction uses a mixture of counts and allows extremely large panels. It gives no such conclusion for a single failing count, a fixed physical grid or paid intermediate reads.
