# Does feedback help when inspections have two prices?

Use the [repair game](../scale/REPAIR.md) with integers $K\ge1$, $M\ge0$ and $0\le d\le\min(K,M)$. An adversary chooses at least $K$ current errors among $K$ old witnesses and $M$ outside items. At most $d$ old witnesses are now correct. Probes cost $A>0$ inside and $B>0$ outside. A certificate requires observing $K$ distinct errors. The adversary commits before the searcher's private coins. Let $F$ be the minimum worst-case expected cost of drawing an entire permutation before searching, stopping at certification. Let $V$ allow a new probe choice after each observation.

Write $D=\min(K,M)$, $r=B/A$, $w_a=\binom Ka\binom Ma$, $u_a=w_a r^a$ and $c_a=a(M+1)/(a+1)$. The two-price theorem gives

$$
V=AK+B\mu,\qquad \mu=\frac{\sum_{a=0}^d u_a c_a}{\sum_{a=0}^d u_a}.
$$

**Theorem.** For interior caps $0<d<D$ the following hold.

* With one possible correction, $F=V$ exactly when $2A\ge BKM(M-1)$.
* With two possible corrections, $F=V$ exactly when $K=M=3$ and $A\ge6B$.
* With three or more possible corrections, $F>V$ for **every** positive price pair. This persists even when outside probes become arbitrarily cheap.

The linear program below gives $F$ at all caps and prices, using $KM$ entries plus one objective variable. We also give an explicit lower bound on every strict gap.

The endpoints give equality. Probe the old set at $d=0$. At $d=D$ use the unrestricted product-weighted first set and uniformly ordered remainder of [Lidbetter, Theorems 2.1 and 2.11](https://epubs.siam.org/doi/10.1137/120893938). Extra errors cannot delay a fixed order.

## An exact program for any cap

It suffices to consider exactly $K$ errors. Delete surplus outside errors and the time to completion cannot decrease. By uniformly relabeling within each group, the searcher can attain its class averages against every placement with $a$ errors outside. Any rule's worst case is at least its largest class average.

For the interleaving of two chains we use Stanley's [inversion encoding, Theorem 3.1](https://math.mit.edu/~rstan/papers/widthtwo.pdf). Its randomized form is the [order polytope, Corollary 1.3](https://math.mit.edu/~rstan/pubs/pubfiles/66.pdf), with one axis reversed.

Index old and outside items by their ranks in the sampled order. Set $h_{ij}$ to the probability that outside rank $j$ precedes old rank $i$. These entries lie in $[0,1]$, increase weakly in $i$ and decrease weakly in $j$. Conversely these constraints suffice. Draw one uniform $\theta$ on $(0,1)$ and put exactly $\operatorname{card}\{j:h_{ij}\ge\theta\}$ outside items before old rank $i$. The counts are nondecreasing and define a valid order. Shuffle the group identities independently.

Take out-of-range binomials as zero. Set $X_{-1}=0$ and

$$
X_a=\sum_{i=1}^K\sum_{j=1}^M h_{ij}
\binom{i-1}{K-a-1}\binom{j-1}{a}.
$$

Then $F$ is the minimum $z$ subject to the constraints above and
$$
C_a=AK+B c_a+\frac{B X_a-A X_{a-1}}{w_a}\le z
\qquad(0\le a\le d).
$$

**Proof.** Old-first costs $AK+B c_a$ in class $a$ by the mean last position of $a$ uniform outside hits. Move outside rank $j$ left past adjacent old rank $i$. A cost increase of $B$ occurs if the old item would finish the certificate alone, which happens for $\binom{i-1}{K-a-1}\binom{j-1}a$ placements. A saving of $A$ occurs if the outside item alone would finish, for $\binom{i-1}{K-a}\binom{j-1}{a-1}$ placements. Every other placement has unchanged cost. Each inversion is introduced once. Dividing by $w_a$ and averaging proves the formula. $\square$

Weighting by $u_a$ and telescoping gives $\sum_a u_a(C_a-V)=B r^d X_d\ge0$. Hence $F=V$ requires every $C_a=V$ and $X_d=0$. For interior caps the coefficient of $h_{K,d+1}$ in $X_d$ is positive. Monotonicity forces all columns beyond $d$ to vanish. Solving the equations gives the equivalent feasibility condition
$$
h_{ij}=0\quad(j>d),\qquad
X_a=r^{-a}\sum_{b=0}^a u_b(\mu-c_b)\quad(0\le a<d).
$$
Indeed the missing last equation follows by telescoping. The feasible set is compact, so infeasibility implies a strict gap.

## One correction

For $d=1$, equality requires just $h_{K,1}=\mu$ with later columns zero. This is feasible exactly when $\mu\le1$, equivalent to the claimed price threshold.

The full optimum also has a scalar formula. For integer $0\le j\le M$ define
$$
q(j)=B c_1+\frac{B(K-1)j(j-1)/2-Aj}{KM}.
$$
Interpolate linearly between consecutive integers. Then
$$
F=AK+\min_{0\le x\le M}\max\{Bx,q(x)\}.
$$

Indeed, for exactly $j$ outside items before the final old item, $X_0=j$ and $X_1\ge(K-1)\binom j2$ from the last row alone. Packing the $j$ outside items immediately before the last old item attains equality. The slopes of $q$ increase, so for a fixed mean $x$ mixing adjacent integers minimizes the mean of $q$. For $K=M=2$ unit prices give $F=13/4>16/5=V$. At $A=2,B=1$ placing one outside item before the last old item gives $F=V=5$.

## Two corrections

Suppose $d=2$ and equality holds. Then $X_0=h_{K,1}+h_{K,2}=\mu$. Only column 2 contributes to $X_1$, with weights 1 and $K-1$ on the last two rows. Hence $X_1\le K h_{K,2}\le K\mu/2$. The final class equation requires $X_1=r w_2(c_2-\mu)$. Substituting $\mu$ gives

$$
\frac{2X_1}{K\mu}
=\frac{2w_2[c_2+w_1(c_2-c_1)r]}{K(w_1 c_1+w_2 c_2 r)}.
$$

This ratio is a positive weighted average of the constant and linear coefficient ratios
$$
\frac{2(K-1)(M-1)}{3K},\qquad \frac M2 .
$$
For $K,M\ge3$ the second exceeds one. The first is at least one unless $K=M=3$. At this exception put $Z=1+9r+9r^2$. Then $\mu=(18r+24r^2)/Z$, $X_1=(24r+54r^2)/Z$ and $2X_1\le3\mu$ exactly when $r\le1/6$.

Conversely, in this range set $h_{3,1}=\mu-X_1/3$ and $h_{3,2}=h_{2,2}=h_{2,1}=X_1/3$, all others zero. The inequality just proved ensures monotonicity and $h_{3,1}=(10r+6r^2)/Z\le1$ since $1-r+3r^2>0$. This realizes both required moments, proving equality. For instance $A=10,B=1$ gives $F=V=30+204/199$. At $A=4,B=1$ the required $X_1=150/61$ exceeds $3\mu/2=144/61$, giving strict separation on the same panel.

## At least three corrections

Suppose $3\le d<D$ and equality holds. Write $x=K-d+1$ and $y=M-d+1$, both at least two. We first derive a necessary inequality on the last two nonzero moments,
$$
d(d-1) X_{d-1}\le (x+1) X_{d-2}. \tag{1}
$$

For $s\in\{x,x+1\}$ let $S_s=\sum_i h_{i,d}\binom{i-1}{s-1}$. Then $S_s/\binom Ks$ is the expected value of $h_{i,d}$ at the maximum $i$ of a uniform $s$-subset of the old ranks. Coupling by the first $s$ ranks of a random permutation shows this expectation is nondecreasing in $s$. With columns beyond $d$ zero, $X_{d-1}=S_x$. In $X_{d-2}$ the last two available columns have weights $1,d-1$, and $h_{i,d-1}\ge h_{i,d}$. Thus $X_{d-2}\ge dS_{x+1}$. Use $\binom Kx/\binom K{x+1}=(x+1)/(d-1)$ to obtain (1).

The target moments violate (1). Put $Z=\sum_{a=0}^d u_a$. From the last two class equations
$$
X_{d-1}=r w_d(c_d-\mu),\qquad
X_{d-2}=r w_{d-1}(c_{d-1}-\mu)+r X_{d-1}.
$$
Multiply both by $Z/r$. The coefficients of $r^b$, $0\le b<d$, in the respective polynomials are
$$
\begin{aligned}
P_b&=w_d w_b(c_d-c_b),\\
Q_b&=w_{d-1} w_b(c_{d-1}-c_b)+P_{b-1},\qquad P_{-1}=0.
\end{aligned}
$$
The second polynomial's coefficient at $r^d$ cancels. All $P_b>0$. Write $t=d-b$. Taking the binomial ratios and using $c_j-c_i=(M+1)(j-i)/[(j+1)(i+1)]$ gives
$$
\frac{Q_b}{P_b}
=\frac{d(d+1)(t-1)}{xyt}
+\frac{b(b+1)(t+1)}{(x+t)(y+t)t}.
$$
Since $(x+1)/(xy)\le3/4$, $(x+1)/(x+t)\le1$ and $(t+1)/(y+t)<1$,
$$
\begin{aligned}
(x+1)\frac{Q_b}{P_b}
&\le\frac{3d(d+1)(t-1)+4(d-t)(d-t+1)}{4t}
\\
&=d(d-1)-\frac{(t-1)(d^2+d-4t)}{4t}
\le d(d-1).
\end{aligned}
$$
The last inequality uses $t\le d$ and $d\ge3$. The first is strict for $b>0$, so summing with weights $P_b r^b$ reverses (1) strictly for every $r>0$. This contradicts equality. $\square$

## An explicit margin when feedback helps

For an interior cap put $T_a=r^{-a}\sum_{b=0}^a u_b(\mu-c_b)$ for $0\le a<d$ and $Z=\sum_{a=0}^d u_a$. Define $L=d^2/(K-d)$. For $d\ge2$ set
$$
R=\frac{K-d+2}{d(d-1)},\qquad
G=R T_{d-2},\qquad W=R r^{2-d}\sum_{b=0}^{d-2}u_b.
$$
For $d=1$ use $G=1$ and $W=0$. Then
$$
F-V\ \ge\ \frac{B\max(0,T_{d-1}-G)}
{r^{1-d}u_d+W+\max(0,L-r) Z/r^d}.
$$
The numerator is strictly positive in every strict case above. This bound need not be sharp.

**Proof.** For any feasible matrix, split off columns $j>d$. Their contribution to $X_{d-1}$ is at most $L X_d$. Indeed the ratio of the old binomial factors at a nonzero numerator entry is $(i-K+d)/(K-d)\le d/(K-d)$, and the outside ratio is $d/(j-d)\le d$. For the remaining columns the proof of (1) gives at most $R X_{d-2}$ for $d\ge2$, using nonnegativity to include all columns on the right. For $d=1$ the first column contributes at most 1.

Take a minimizing matrix and put $\delta=F-V$. Each $C_a-V\le\delta$. The weighted sum identity gives $0\le X_d\le Z\delta/(Br^d)$. The last class equation gives
$$
X_{d-1}=T_{d-1}+rX_d-r^{1-d}u_d(C_d-V)/B
\ge T_{d-1}+rX_d-r^{1-d}u_d\delta/B.
$$
For $d\ge2$, telescope through class $d-2$ to obtain $R X_{d-2}\le G+W\delta/B$. Thus in all cases $X_{d-1}\le G+W\delta/B+L X_d$. Combining the estimates gives
$$
T_{d-1}-G\le(r^{1-d}u_d+W)\delta/B+(L-r)X_d.
$$
The last term is nonpositive for $L\le r$. Otherwise use the upper bound on $X_d$. Since $\delta\ge0$, this proves the claim. $\square$

At $d=1<D$ and $A\le (K-1)B$ the bound is exact. Here $r\ge L$ and $\mu>1$ since $BKM(M-1)>2A$. The lower bound becomes $A(\mu-1)/(KM)$. Placing exactly one outsider before the last old item gives worst cost $AK+q(1)$ since $q(1)>B$. The identity $B(c_1-\mu)=A\mu/(KM)$ shows this exceeds $V$ by exactly the lower bound.

## A ceiling on relative savings

Let $U=AK+B c_d$ be the worst expected cost of old-first, with a uniform shuffle outside. If both rules incur the same additional cost $H\ge0$, every feasible cap satisfies

$$
\begin{aligned}
\frac{F-V}{F+H}
&\le \frac{\min\{Ad/(K-d+1),\,d\max(A,B)/(K+1)\}}{U+H}
\\
&\le \min\left\{\frac{d}{K(K-d+1)},\frac{1}{K+1}\right\}.
\end{aligned}
$$

**Proof.** Place exactly $K-d$ old errors and $d$ outside errors independently and uniformly within their groups. Even with feedback, successive observations in either group expose a uniform shuffle of that group's bits. Conditional on the history all unqueried labels within a group are exchangeable, so two independent shuffled strings generate the same observations for any interleaving. A certificate must reach the last error in each string. In a string of length $n$ with $s$ errors, the expected last error position is $s(n+1)/(s+1)$ by symmetry of the $s+1$ gaps, with position zero for $s=0$. Hence

$$
V\ge A\frac{(K-d)(K+1)}{K-d+1}+B c_d=U-\frac{Ad}{K-d+1}.
$$

At $d=K$ there is no required old hit and this lower bound is just $B c_K$. In that unrestricted case $F=V$. The [old-first bound](../scale/REPAIR.md) also gives $U-V\le d\max(A,B)/(K+1)$. Since $F\le U$ and $(z-V)/(z+H)$ increases with $z>0$, we may replace $F$ by $U$ in both numerator and denominator. This proves the first inequality. The second follows from $U\ge AK$ and $U\ge d\max(A,B)$ since $K\ge d$ and $c_d\ge d$. For $d=0$ both savings and the first bound vanish. $\square$

For example, $K=100$ and $d=5$ allow a relative minimax saving of at most $1/1920$, about $0.0521\%$, at any pair of positive item prices. This compares two optimized worst-case costs. The common work must be identical, and the bound does not extend to charges for entire batches.

[Small exact checks](test_fixed.py) enumerate interleavings and placements, solve 80 finite games by rational simplex pivots and test the moment obstruction. At $K=M=4,d=3$ these games give $F-V=31/3864$ for unit prices and $635/759942191688$ for $A=100,B=1$. The classification gives no uniform margin as $r$ tends to zero. At fixed $A$, old-first already costs at most $AK+B c_d$ while $V\ge AK$. The game concerns additive costs on a promised failure and does not imply wall-clock savings.
