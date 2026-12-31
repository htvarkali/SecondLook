# When extra paid looks cannot raise the critical price

Use the [panel score](../PANELS.md) with a single failing count and linear savings. Every screen buys a first look fixed before observing the prefix. The risk bound $\alpha$ applies conditional on that first length, including when a lottery selects it. Subsequent observations may depend on everything seen so far. Only actual visits need be charged.

At observed fraction $f$, put $t=f/(1-f)$, $g(t)=1/(1+t)$ and $x=D\sqrt t$. In the Gaussian experiment the standardized signal has mean zero on the boundary pass and $x$ on failure, with variance one. Equivalently, observe a standard Brownian motion at time $t$ with drift zero or $D$ respectively. This representation follows by dividing the signed Brownian bridge at $f$ by $1-f$, giving covariance $\min(t,s)$ and failure mean $Dt$. Allow all finite positive times. With $\Phi$ and $\phi$ the standard normal distribution function and density, define
$$
z=\Phi^{-1}(1-\alpha),\qquad
G=G_\alpha(D)=\sup_{t>0} g(t)\Phi(D\sqrt t-z).
$$
This $G$ is conditional on failure. For failure share $\varphi$ the one-look critical price is $\varphi G$.

**Theorem.** For $\varphi=1$, the adaptive critical price equals $G$ in each of the following regions.

* $\alpha\ge 0.01$ and either $0<D\le 0.354$ or $D\ge 2$.
* $\alpha\ge 1-\Phi(3\Phi^{-1}(2/3))$ and any $D>0$.

The adaptive to single price ratio also converges to one in these regions on uniform panels with $T/N\to p\in(0,1)$, $(T-k)/\sqrt{Np(1-p)}\to D$ and all lengths available. There is no fixed bound on the number of allowed looks. The regions are sufficient. The [two-look construction](LOWER.md) shows that equality can fail at intermediate separation.

## The extra value of a paid observation

For $s>t\ge0$ let $h=D\sqrt{s-t}$ and define
$$
H(t,s)=\max_{u\in\mathbb R}\{g(s)\Phi(u+h)-g(t)\Phi(u)\},\qquad
C=\sup_{s>t\ge0} H(t,s).
$$
The maximizing increment test has null rejection probability $\Phi(u)$ with $u=\log(g(s)/g(t))/h-h/2$, by differentiation. A sufficient no-gain condition is $C\le\varphi G$.

To see this, let $F$ be the failure law, $P$ the boundary pass law and $M_t=dP_t/dF_t$ the likelihood ratio of the observations through $t$. For a multiplier $\lambda\ge0$, consider $V_t=(g(t)-\lambda M_t)_+$. Conditional on the past, the next proposed visit $s$ is fixed once any private coins have been drawn. Write $R=M_s/M_t$. Its conditional law under $F$ is that of $\exp(h Z-h^2/2)$ for $Z$ standard normal, with mean one. As a function of $c=\lambda M_t$,
$$
\mathbb E_F[(g(s)-cR)_+\mid\mathcal F_t]-(g(t)-c)_+
$$
is nondecreasing up to $g(t)$ and nonincreasing thereafter. Indeed the first term is nonincreasing and 1-Lipschitz. At $c=g(t)$ the difference is $H(t,s)$ by the likelihood ratio test on the independent increment. Thus the expected increase in $V$ is at most $C$ per extra visit, including visits chosen in response to the data.

Choose $\lambda$ so that $\{g(t_1)>\lambda M_{t_1}\}$ is the level-$\alpha$ test at the fixed first time $t_1$. The gross expected reward $B_F$ on failures is at most $\lambda\alpha$ plus the expected $V$ at the final visited time. This follows by bounding the penalized reward on rejection by $V$ and on completion by zero. Summing the conditional increases over visits gives
$$
B_F\le \lambda\alpha+\mathbb E_F V_{t_1}+ C(\mathbb E_F L-1)
=g(t_1)\Phi(D\sqrt{t_1}-z)+ C(\mathbb E_F L-1).
\tag{P1}
$$
Here $L$ is the number of visits. Truncating after a finite number of visits and completing there proves (P1) for any finite mean by passage to the limit. Infinite mean cannot yield positive net saving at a positive price.

Every candidate pays at least once, so $\mathbb E L\ge1+\varphi(\mathbb E_F L-1)$. This proves the general condition and permits averaging over first times subject to their individual caps. More generally, using also $B_F\le1$, the factor is bounded by
$$
\sup_{v\ge0}\frac{\min(1,G+Cv)}{G(1+\varphi v)}
=\max\left\{1,\frac{1}{G[1+\varphi(1-G)/C]}\right\}.
$$

**Using the first-look shortfall.** A stronger condition for $\varphi=1$ uses a nonnegative bounded function $w$ of the signal. Suppose for every $s>t\ge0$, with $x=D\sqrt t$ and $y=D\sqrt s$,
$$
g(t)\Phi(x-z)\le G[1-w(x)],\qquad
H(t,s)\le G[1+w(x)-w(y)].
\tag{P2}
$$
Then the same proof with $V_t+G w(x)$ in place of $V_t$ gives $B_F\le G\mathbb E_F L$. The first inequality pays for the initial correction. The second bounds each expected increase by $G$. This permits some increments to be worth more than $G$ when bought from a first look that is suboptimal on its own.

## Small signals

Set $a=D^2(1+t)$, $A=\Phi(u+h)$ and $B=\Phi(u)$. Then
$$
\frac{g(s)A-g(t)B}{D^2}
=\frac{A}{a+h^2}-\frac{B}{a}
\le \left(\frac{\sqrt A-\sqrt B}{h}\right)^2
\le K,\qquad
K=\sup_y\frac{\phi(y)^2}{4\Phi(y)}.
$$
The first bound follows by maximizing over $a>0$ at $a=h^2\sqrt B/(\sqrt A-\sqrt B)$. The second uses the mean value theorem on $\sqrt\Phi$. Thus $C\le KD^2$ for all $D$.

The maximum defining $K$ occurs at $y=-q$ where $q>0$ satisfies $2q\Phi(-q)=\phi(q)$. Indeed, differentiating gives the stated sign change because
$$
q\Phi(-q)/\phi(q)=\int_0^\infty \exp(-v-v^2/(2q^2))\,dv
$$
increases from zero to one. We have $q<0.61201$ and $K=q\phi(q)/2<0.10123$ since $q\phi(q)$ increases up to one. When $\alpha\ge0.01$, $z<2.3264$. For $D\le0.354$, the single choice $x=0.21$ gives
$$
G/D^2\ge\frac{\Phi(-2.1164)}{0.354^2+0.21^2}>0.10126>K.
$$

## Large risk allowances

Write $U(h)=2\Phi(h/2)-1$. This is the maximum of $\Phi(u+h)-\Phi(u)$ over $u$. Since $g(t)\ge g(s)$,
$$
H(t,s)\le g(s)U(h)\le\frac{D^2}{D^2+h^2}U(h).
$$
Consequently $H(t,s)\le G$ whenever $R_z(h)=2\Phi(-h/2)-\Phi(z-h)\ge0$, using the single signal $h$. For positive $z$, the derivative $\phi(h-z)-\phi(h/2)$ is negative, positive and negative on the intervals cut out by $2z/3$ and $2z$. The limiting value at infinity is zero. Hence $R_z(h)\ge0$ for every $h\ge0$ if $2-3\Phi(z/3)\ge0$. Monotonicity in $z$ includes nonpositive $z$ as well. This proves the second region.

## Large signals

Suppose $D\ge2$ and $\alpha\ge0.01$. By the preceding result it suffices to handle $1.29\le z\le2.3264$, since $\Phi(0.43)<2/3$. Set
$$
b=\max(1,z-0.3264),\qquad w(x)=\frac{(b^2-x^2)_+}{5}.
$$
Thus $1\le b\le2$ and $0.29\le z-b\le0.3264$. The fixed single signal $b+1$ gives
$$
G\ge\frac{D^2 p_0}{D^2+(b+1)^2},\qquad p_0=0.749<\Phi(0.6736).
$$

**Initial correction.** For $x\ge b$ the first part of (P2) holds by definition of $G$. Otherwise write $d=b-x$ and $r=1+d$. Since $D^2\ge4$,
$$
\frac{g(t)\Phi(x-z)}{G}+w(x)
\le \left(1+\frac r2+\frac{r^2}6\right)\frac{\Phi(-d-0.29)}{p_0}
     +\frac{d(4-d)}5 <1. \tag{P3}
$$
Indeed the ratio $(D^2+(b+1)^2)/(D^2+x^2)$ is at most $1+r(2x+r)/(4+x^2)$. The bound $(2x+r)/(4+x^2)\le c=1/2+r/6$ follows by completing the square, since $4c^2-rc-1=r(3-r)/18\ge0$. The last inequality in (P3) is verified below for $0\le d\le2$.

**Visits ending at $y\ge b$.** The normal comparison
$$
U(h)\le\Phi(\sqrt{4+h^2}-2.3264)\le\Phi(\sqrt{b^2+h^2}-z)
\tag{P4}
$$
holds for $h\ge0$. For the first inequality use the finite check below up to $4.04$. Beyond this point $R_{2.3264}(h)\ge0$ by its positive value at $4.04$ and the derivative calculation above. For the second inequality use $\sqrt{4+h^2}-\sqrt{b^2+h^2}\le 2-b$. Comparing $g(s)U(h)$ to the single signal $\sqrt{b^2+h^2}$ gives
$$
\frac{H(t,s)}G\le\frac{D^2+b^2+h^2}{D^2+x^2+h^2}
=1+\frac{b^2-x^2}{D^2+y^2}\le 1+w(x).
$$
Here $y^2=x^2+h^2$ and $D^2+y^2\ge5$. This proves the second part of (P2) when $w(y)=0$.

**Visits ending at $y<b$.** Now $0<h<2$. Write $a=D^2+x^2\ge4$. The maximizing $u$ in $H(t,s)$ satisfies $u=-h/2-\log(1+h^2/a)/h\ge-3h/4$. With $k(h)=\Phi(-3h/4)$,
$$
\frac{H(t,s)}G
\le \frac{a+9}{p_0(a+h^2)}
     \left[U(h)-\frac{h^2}a k(h)\right]
\le 1+\frac{h^2}{5}=1+w(x)-w(y).
$$
The first step uses $g(t)/g(s)=1+h^2/a$ and the lower bound on $G$ at $b+1\le3$. For the second, put $Z=p_0(1+h^2/5)$. After clearing denominators, the required difference is
$$
Z a(a+h^2)-(a+9)(aU(h)-k(h)h^2).
$$
Its coefficients in descending powers of $a-4$ are all positive for $0\le h\le2$,
$$
Z-U(h),\qquad (8+h^2)Z-17U(h)+k(h)h^2,\qquad
4(4+h^2)Z-13(4U(h)-k(h)h^2).
\tag{P5}
$$
This finishes the proof of (P2).

**Finite checks.** The [rational verifier](upper.py) checks all decimal inequalities using alternating series and Taylor bounds. Run `python -B upper.py` from this directory. For (P3)–(P5) it covers each indicated interval by closed intervals of width $0.01$. In (P3) it uses the left endpoint for the decreasing normal tail and the right endpoint for the increasing factors. In (P4) it rounds the square root at the left endpoint down to a multiple of $10^{-5}$ and compares to $U$ at the right endpoint. In (P5) it uses lower bounds for $Z,k(h),h^2$ and upper bounds for $U(h)$. Thus the checks certify whole intervals.

## Uniform transfer to all finite lengths

Take the sequence of panels in the theorem. Define $g_n=1-n/N$ and $M_n=P(\text{prefix})/F(\text{prefix})$ on failure paths, with $P$ at $T$ and $F$ at $k$. Formula (P1) has a finite-panel version. The first-look multiplier is chosen at the likelihood ratio cutoff, with randomized ties as in [Proposition 5](../PANELS.md). If all failure paths can already be rejected, use $\lambda=0$. Pass-only words can be ignored in the upper bound, since excluding their rejection only reduces the penalty paid under $P$. At the initial test they yield no power. Thus $\lambda\alpha+\mathbb E_F V_{n_1}=g_{n_1}\pi_{n_1}$.

For a common prefix of length $n$ with $X_n=j$, the next $m-n$ bits under $P,F$ are samples from panels of size $N-n$ with totals $T-j,k-j$. The conditional mean of $M_m/M_n$ under $F$ is at most one, so the same Lipschitz argument applies. At the maximum $c=g_n$ the increase is exactly
$$
\max_{\text{tests}}\{g_m\Pr_F(\text{reject}\mid j)-g_n\Pr_P(\text{reject}\mid j)\}.
\tag{P6}
$$
A lower tail of the increment count maximizes (P6) by the likelihood ratio order. If the current prefix is impossible under $P$, $M_n$ stays zero and the increase is nonpositive.

Uniformly over common prefixes with $|j-nk/N|\le N^{2/3}$ and all $n<m<N$, (P6) is bounded by $C+o(1)$. With the continuous correction $w$ above it is also bounded by $G[1+w(x_n)-w(x_m)]+o(1)$, where $x_j=D\sqrt{j/(N-j)}$. To prove this, pass to any subsequence with $n/N\to f$, $m/N\to f'$. Three cases suffice.

* If $f'=1$, (P6) is bounded by $g_m\to0$.
* If $f=f'<1$, the increment has length $o(N)$. The two remaining proportions converge to $p$ and differ by $O(N^{-1/2})$. Along every common incremental history the next-bit probabilities stay away from zero and one. As in Proposition 5, the second moment of the increment likelihood ratio is at most $(1+O(1/N))^{m-n}\to1$, so the total variation distance tends to zero.
* If $f<f'<1$, the remaining proportions converge to $p$. The standardized gap for the remaining panel tends to $D/\sqrt{1-f}$. At sampling fraction $(f'-f)/(1-f)$ its standardized mean separation therefore tends to $h=D\sqrt{s-t}$, with $t=f/(1-f)$ and $s=f'/(1-f')$. The two increment count laws, centered and scaled under the boundary pass, converge to normals of means zero and $-h$, both of variance one, by the hypergeometric limit in Proposition 5. Their distribution functions converge uniformly since both limits are continuous. Maximization over lower tails in (P6) thus gives $H(t,s)$ in the limit.

This proves both uniform bounds by compactness and (P2), since $w$ is nonincreasing. The probability under $F$ of an atypical prefix at a fixed $n$ is at most $2\exp(-2N^{4/3}/n)$ by the sampling-without-replacement Hoeffding bound. The contribution to the sum of increases from all such prefixes is at most $2N\exp(-2N^{1/3})$, since each length is visited at most once and $0\le V_n\le1$.

Consequently for every policy, even when the number of possible jumps grows with $N$,
$$
B_F\le G_{f,N}+(C+o(1))(\mathbb E_F L-1)+o(1),\qquad
G_{f,N}=\max_{1\le n<N} g_n\pi_n\to G.
$$
Both remainders are uniform in the policy. In the large-signal case use the corrected potential $V_n+G w(x_n)$. The atypical bound on increases is unchanged because $w$ is nonincreasing. The initial value $g_n\pi_n+G w(x_n)$ is at most $G+o(1)$ uniformly in $n$ by (P2) and the subsequence limits in Proposition 5, including the endpoint limits $0$ and $\alpha$ for the single reward. Thus
$$
B_F\le G+o(1)+(G+o(1))(\mathbb E_F L-1).
$$
This proves the theorem for $\varphi=1$. In the uncorrected bound, dividing by the expected number of charges proves convergence of the factor to one whenever $C\le\varphi G$, with fixed failure share $\varphi>0$. Single looks give the matching lower bound. This is a statement about the price per paid look and gives no elapsed-time comparison.
