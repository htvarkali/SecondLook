# A search policy for unknown target count and arbitrary inspection prices

Can a searcher be optimal for every possible number of errors without knowing that number when ordering inspections? We give a construction and apply it to a turnover constraint with distinct inspection prices.

## A universal equalizer on one group

Let $S$ be a finite set of locations with positive known costs and fixed hidden bits. Write $t(S)$ for their cost sum and $e_j(S)$ for the elementary symmetric sum of their costs at degree $j$, with $e_0=1$ and zero outside the feasible range. Put $q_j(S)=e_{j+1}(S)/e_j(S)$ for $0\le j\le |S|$. The cost through zero hits is zero. Requesting more hits than are available costs a full scan.

**Lemma.** A single randomized online ordering of $S$, using the observed bits but never the total hit count, satisfies both properties.

* On each nonempty hit set of size $s$, the expected cost through the last hit equals $t(S)-q_s(S)$.
* Under common random coins, adding hits cannot increase the cost through any prescribed number of hits.

The known-cardinality value and product-weighted adversary are due to [Lidbetter](https://epubs.siam.org/doi/10.1137/120893938). See also [the survey, Section 6, equations (3) and (4)](https://arxiv.org/abs/2502.10551). Our assertion is one adaptive ordering working for all cardinalities at once, with pathwise monotonicity. The ordering does not announce that the last hit has occurred without knowing the number needed.

**Construction.** Start with the cheapest location and insert each subsequent location in order of increasing price. Suppose the existing set $S$ has size $n$ and the new location costs $c\ge\max_{i\in S}c_i$. Independently of the previous randomness choose $J$ in $\{0,\ldots,n\}$ with

$$
\Pr(J<s)=\frac{c+q_s(S)}{c+q_{s-1}(S)},\qquad 1\le s\le n .
$$

Insert the new probe immediately after the $J$th hit of the old order. Zero means before any probe. If the old order has too few hits, append the probe. The old order resumes ignoring the inserted outcome. Thresholds can all be drawn before searching. The interleaving is causal, since the old process can be paused and resumed.

**Why these are cumulative probabilities.** We prove the stronger lemma that $q_s$ is decreasing and $c+q_s$ is log-convex. Let $P(z)=\prod_{i\in S}(1+c_i z)$. For $1\le s<n$, the polynomial $P^{(s-1)}(z)/P^{(s-1)}(0)$ factors as $\prod_i(1+x_i z)$ where $0<x_i\le c$ by Rolle's theorem with multiplicities. Define

$$
a=\sum_i x_i,\qquad b=\frac{\sum_i x_i^2}{a},\qquad
v=\frac{\sum_i x_i^3}{a}-b^2\ge0 .
$$

Here $v$ is the variance of $x_i$ under weights $x_i/a$. The first three nonconstant coefficients give

$$
q_{s-1}=\frac{a}{s},\qquad q_s=\frac{a-b}{s+1},\qquad
q_{s+1}=\frac{a-2b+2v/(a-b)}{s+2}.
$$

The formula includes a zero cubic coefficient when the derivative has degree two. Hence $q_{s-1}>q_s$ and $q_n=0$. The three successive terms of $c+q$ equal or dominate the values of $c-b+(a+sb)/j$ at $j=s,s+1,s+2$, with equality at the first two. This function is log-convex on positive arguments since $c\ge b$ and the reciprocal and constant are nonnegative log-convex sequences closed under addition by Cauchy–Schwarz. The desired log-convexity follows. A singleton gives the claim directly. We also have decreasing nonnegative successive drops $q_{j-1}-q_j$, by ordinary convexity.

**Proof of the equalizer.** Write $p_s=\Pr(J<s)$. If the inserted item is a miss and the existing group has $s$ hits, the expected bill through the last hit is $t(S)-q_s+cp_s$. If the inserted item is a hit and $S$ has $s-1$ hits, the bill is $t(S)+c-p_s q_{s-1}$. Indeed, on $J\ge s$ the entire old group is scanned, and otherwise only the prefix through the last old hit is required. This holds even for $s=1$ by the convention on zero hits. These expressions agree and the common saving from a full scan is

$$
p_s q_{s-1}
=\frac{e_{s+1}(S)+ce_s(S)}{e_s(S)+ce_{s-1}(S)}.
$$

With all $n+1$ locations hit the full scan is mandatory. This proves the claim by induction.

For monotonicity fix a positive requested count $h$ and all coins. If $J<h$, the inserted location is always charged and the old prefix needs $h$ hits minus the new location's bit, whether or not that many are present. If $J\ge h$, the service cost is the old prefix through $h$ hits plus $c$ only if the old set has fewer than $h$ hits. In both cases adding hits can only reduce the bill by induction. $\square$

**Why one fixed permutation mixture does not suffice.** For a random bit-independent order let $P_i$ consist of the predecessors of location $i$. The expected saving through the last hit on set $H$ is the expectation of $\sum_i c_i\mathbf{1}\{H\subseteq P_i\}$. If this were $q_{|H|}$ for every $H$, inclusion-exclusion over all $H$ would give the expected first probe cost as

$$
\sum_{s=0}^n (-1)^s\binom{n}{s} q_s .
$$

Indeed a location contributes only when it has no predecessor. For prices $1,1,1,21,21$ the expression is $-4965/7163$, impossible. This separates a common order across counts from common adaptive search. It does not separate the two policies for a single specified count.

## Search with an interval promise

Let $O$ and $E$ be two groups with positive, known, individually arbitrary prices. Fix $K\ge1$, $0\le b\le d\le\min(K,|E|)$ and $|O|\ge K-b$. The hidden hit set has at least $K$ members, including at least $K-d$ old hits in $O$ and at least $b$ exterior hits in $E$. A certificate requires inspecting $K$ distinct hits. Promises alone cannot supply one. The exact placements with $K$ hits have exterior count $a$ from $b$ through $d$. Define

$$
\begin{aligned}
u_a&=e_{K-a}(O)e_a(E),\qquad
f_a=q_{K-a}(O),\qquad g_a=q_a(E),\\
Z&=\sum_{a=b}^d u_a,\qquad
H=\frac{u_b f_b+\sum_{a=b}^d u_a g_a}{Z}.
\end{aligned}
$$

**Theorem.** The least worst-case expected bill is $t(O)+t(E)-H$. For $|O|=K,b=0$ we recover the turnover problem, now with arbitrary prices. No batch setup fee is included.

**A general bound from the upper shadow.** For any nonempty family $\mathcal F$ of feasible exact placements put $w(X)=\prod_{i\in X}c_i$ and sum these weights to define the weight of a family. Let $\mathcal U$ consist of all one-element extensions of members of $\mathcal F$, each counted once. Against a distribution on $\mathcal F$ proportional to weight the expected saving of any policy is at most $w(\mathcal U)/w(\mathcal F)$.

Fix all coins. For each uninspected location $i$ on placement $X$ the weighted saving is $w(X)c_i=w(X\cup\{i\})$. Each extension $Y=X\cup\{i\}$ can occur at most once. Running the same policy with bits $Y$ gives the same responses through the certificate because $i$ was never probed on $X$. The first $K$ hits identify $X$ uniquely, leaving only $i$. Summing and averaging proves the bound even for adaptive orders.

For the interval, extensions have outside count from $b$ through $d+1$, restricted by available locations. The extensions at $b$ contribute $u_b f_b$. The others contribute $\sum_{a=b}^d u_a g_a$. The ratio is exactly $H$. Equality is special to structure. For example, two disjoint pairs on four unit-price locations have ratio two, but the worst-case expected saving is only $3/2$. The first probe identifies the pair and misses with probability at least one half against some pair. Choosing that probe uniformly and finishing the identified pair attains the bound of $3/2$.

**Matching policy.** If $b=d$, choose the deterministic quota $J=b$. Otherwise choose a quota $J$ with $L_j=\Pr(J\ge j)$, $L_b=1,L_{d+1}=0$ and

$$
L_j=\frac{\sum_{a=j}^d u_a(H-g_a)}{u_j f_j},
\qquad b<j\le d .
$$

Use independent universal orderings in the two groups. Search outside until $J$ hits or exhaustion, then old, then resume outside if necessary. Stop on the $K$th hit. In class $a$ with exactly $K$ hits, old cost is saved by $f_a$ in expectation if $J\ge a$ and zero otherwise. Outside cost is saved by $g_a$ if $J\le a$ and zero otherwise. The outside search can resume with an unknown number of hits left. The same ordering equalizes the final cost in every case. The expected saving is therefore

$$
f_a L_a+g_a(1-L_{a+1})=H.
$$

This identity follows from $u_j f_j=u_{j-1}g_{j-1}$ and the definition of $H$. For $o$ actual old hits and $e$ actual outside hits, the old prefix requested is through $K-\min(J,e)$ hits and the outside prefix through $\max(J,K-o)$ hits, with an unachievable request costing a full scan. Adding hits decreases neither group's availability and can only reduce both requested lengths. The pathwise monotonicity of each universal ordering therefore covers every surplus placement.

**Quota validity.** Assume $b<d$. The identity $ZH=\sum_{a=b}^d u_a f_a+u_d g_d$ gives $H\ge f_b$. The original formula gives $H\ge g_d$. Thus $L_{b+1}\le1$ and $L_d\ge0$ by the first and last saving equations. The increments of $f_a$ are positive and nondecreasing. The drops of $g_a$ are positive and nonincreasing. Both follow from the ratio lemma. For $b<a\le d$ subtract successive saving equations to obtain

$$
\begin{aligned}
f_{a-1}(L_{a-1}-L_a)+g_a(L_{a+1}-L_a)
&=t_a(L_a-h_a),\\
t_a&=f_a-f_{a-1}+g_{a-1}-g_a,\\
h_a&=(g_{a-1}-g_a)/t_a.
\end{aligned}
$$

The $h_a$ are nonincreasing. At a local minimum $L_a\ge h_a$ and at a local maximum $L_a\le h_a$. A strict rise would therefore give an interior local minimum followed by a larger interior local maximum, impossible by the two bounds and monotonicity of $h_a$. This proves that the quota probabilities are nonnegative and sum to one. $\square$

## How much can old-first lose?

Take $b=0$, $|O|=K$ and $d>0$. Let $C$ be the maximum price. A fixed randomized policy scans all old items first, in any order, and then uses the known-count static equalizer for $d$ exterior hits from [Lidbetter](https://epubs.siam.org/doi/10.1137/120893938). Its worst-case saving is $g_d$. Indeed for exactly $d$ exterior hits and $K-d$ old hits it saves exactly that much in expectation. A smaller exact exterior set can be extended to $d$ hits for a pathwise upper bound on the exterior bill. Every surplus placement contains an exact one, and adding hits cannot increase the bill of a fixed order. Consequently the absolute gap of the best fixed policy from the adaptive optimum is at most

$$
0\le H-g_d\le \frac{dC}{K+1}.
$$

To prove the inequality, let $\mu_j$ be the expected sum of prices of a product-weighted $j$-subset of $E$. Any given item's inclusion probability is nondecreasing in $j$. For $j\ge1$ it equals $c_i/(c_i+q_{j-1}(E\setminus\{i\}))$. The increases sum to one per step, so $0\le\mu_j-\mu_{j-1}\le C$. Counting weighted extensions gives $(j+1)g_j=t(E)-\mu_j$.

Count each set in the upper shadow with all its $K+1$ possible deletions. All deletions return an exact permitted set except old deletions from the top class $d+1$. Those exceptions have total weight, with multiplicity, $(K-d)u_d g_d$. From a permitted exact set of class $a$, unhit old items cost at most $aC$ in total. Unhit exterior items cost $(a+1)g_a$ on average. Therefore

$$
\begin{aligned}
(K+1)ZH
&\le \sum_{a=0}^d u_a\{aC+(a+1)g_a\}+(K-d)u_dg_d\\
&\le Z\{dC+(d+1)g_d\}+(K-d)u_dg_d\\
&\le Z\{dC+(K+1)g_d\}.
\end{aligned}
$$

For equal prices and $d=K\le |E|$ the old-first bound is tight although even the best static policy then attains the unconstrained optimum. The [exact checks](test_universal.py) compare the interval game with a separate recursion and verify the obstruction to a common fixed order.
