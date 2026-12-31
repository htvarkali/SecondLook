# An exact search policy for two private guarantees

In [the shared-slot game](SHARED.md), allow arbitrary inspection prices, private quotas and shared count $q$. Suppose the groups split into two nonempty classes $A,B$ with common private guarantees $\ell_A\ge\ell_B$ within the classes. The effective prices $1/a_i$ may differ even within each class. This includes any number of exceptional groups sharing a second guarantee.

Put $\alpha=\ell_A-\ell_B$, $b=\max(0,q-|B|)$ and $d=\min(q,|A|)$. For $b\le r\le d$ set

$$
w_r=e_r(a_A)e_{q-r}(a_B),\qquad
f_r=\frac{e_{r-1}(a_A)}{e_r(a_A)},\qquad
g_r=\frac{e_{q-r-1}(a_B)}{e_{q-r}(a_B)}.
$$

**Theorem.** The exact guaranteed saving is

$$
S=L-q\ell_B+C,\qquad
C=\min_{b\le u\le d}
\frac{w_u f_u+\sum_{r=u}^d w_r(g_r-\alpha r)}
     {\sum_{r=u}^d w_r}.
$$

In particular, the all-bases bound holds with equality exactly when $b$ is a minimizer. Computing every candidate takes a single reverse scan once the symmetric sums are available. The theorem extends the one-exception calculation in [the shared-allowance analysis](SHARED.md) and uses the [universal ordering and its ratio lemma](../sequential/UNIVERSAL.md).

## Upper bound from a suffix of deficiency counts

Restrict the product-weighted adversary to exact placements with $r\ge u$ deficient groups in $A$ and $q-r$ in $B$. Divide all masses by $\prod_i E_{i,k_i}$. Each class of placements indexed by $r$ has mass $w_r$. Deleting a miss from a sound group contributes $w_r(L-q\ell_B-\alpha r)$ to the shadow. Deleting from a deficient group in $B$ contributes $w_r g_r$ and deleting from a deficient group in $A$ contributes $w_r f_r$. These counts use distinct sets within each deletion type, as every resulting configuration extends by one miss of that type whenever the type is possible.

For $r>u$ the last collection is exactly the preceding class's deletions from deficient groups in $B$, since each possible set of the remaining $q-1$ deficiencies extends both ways. In particular $w_r f_r=w_{r-1}g_{r-1}$. The only extra term after deduplication is $w_u f_u$. Applying the deletion bound proves the upper bound for every $u$.

## A random quota

Choose a minimizer $u$. Define $P_{d+1}=0$ and

$$
P_j=\begin{cases}
1 & b\le j\le u,\\
\displaystyle\frac{\sum_{r=j}^d w_r(C+\alpha r-g_r)}{w_j f_j}
& u<j\le d .
\end{cases}
$$

The two classes are nonempty and $1\le q<m$, so $b<d$. For $j>u$ we have $f_j>0$. When $u=d$ the quota is deterministic. A target of zero sound groups requires no visits. We show these are tail probabilities. For all $u\le r\le d$, cancellation gives

$$
f_rP_r+g_r(1-P_{r+1})=C+\alpha r.
$$

Minimality gives $P_j\le1$ for $j>u$. Since $g_r-\alpha r$ decreases, $C$ is at least its weighted mean on the minimizing suffix, which is at least its weighted mean on each shorter suffix. Hence $P_j\ge0$.

The ratio lemma applied to prices $1/a_i$ shows that $f$ is increasing and convex while $g$ is decreasing and convex, by complementation. For $u<j\le d$ put $F_j=f_j-f_{j-1}>0$, $G_j=g_{j-1}-g_j>0$. Subtract consecutive equations to obtain

$$
f_{j-1}(P_{j-1}-P_j)+g_j(P_{j+1}-P_j)
=(F_j+G_j)(P_j-h_j),\qquad
h_j=\frac{G_j+\alpha}{F_j+G_j}.
$$

The sequence $\min(1,h_j)=1-(F_j-\alpha)_+/(F_j+G_j)$ is nonincreasing because $F_j$ increases weakly and $G_j$ decreases weakly. A rise would give an interior local minimum followed by a larger interior local maximum, as the endpoints are one and zero. At the minimum $P_j\ge h_j$ and at the maximum $P_j\le h_j$, contradicting that monotonicity and $P_j\le1$. Thus $P_j$ decreases weakly.

For $r<u$ the left side of the saving equation equals $f_r$. When $u>b$, comparing the candidates $u-1$ and $u$ gives $f_{u-1}-\alpha(u-1)\ge C$, using $w_{u-1}g_{u-1}=w_u f_u$. The equation at $u$ gives $f_u-\alpha u\le C$. Convexity of $f_r-\alpha r$ therefore gives $f_r-\alpha r\ge C$ for every earlier $r$ as well.

## Attainment and surplus hits

Use independent universal orderings of the two classes at effective prices $1/a_i$, treating each sound group as a hit. Draw $J$ with $\Pr(J\ge j)=P_j$. Seek $|B|-q+J$ sound groups in $B$ or exhaust it, then visit $A$, resuming $B$ if needed. Stop these visits when $m-q$ sound groups have been found. A visit requests the full quota or exhausts the group. Use reduced quotas in every unvisited group, always stopping at the physical certificate. Use independent within-group orders as in [the shared-allowance analysis](SHARED.md).

With exactly $q$ deficiencies, class $A$ is searched through its last sound group if $J\ge r$ and exhausted otherwise. Class $B$ is searched through its last sound group if $J\le r$ and exhausted otherwise. The universal equalizer thus gives mean unvisited price $f_rP_r+g_r(1-P_{r+1})$. Every sound group is visited and contributes at least its private guarantee. This yields $L-q\ell_B+C$ or more.

For fewer deficiencies extend to $q$ independently of all coins. Under the same group-level coins, making more groups sound can only remove visits. Indeed the insertion proof of the universal ordering gives containment of visited sets for every fixed target. If the insertion threshold is below the target, the inserted location is always visited and the old target can only decrease. Otherwise the old target is unchanged and the insertion is used only on a shortfall. Induction proves containment, also for a decreasing target by prefix inclusion. In our schedule the respective requested sound counts are $m-q-\min(|B|-q+J,s_B)$ in $A$ and $\max(|B|-q+J,m-q-s_A)$ in $B$, where $s_A,s_B$ are available sound counts. Neither increases. An unvisited group guarantees $1/a_i\ge\ell_i$, a visited sound group guarantees $\ell_i$, and a visited deficient group guarantees zero. Thus the conditional guarantees can only improve. $\square$

**Example with a strict gap.** Take five unit-price pairs with one private slot apiece and two singletons of price two with no private slots. For $q=2$ the three candidate values of $C$ in order are $-1/21,-1/20,0$. Thus $S=49/20$ while the all-bases bound is $103/42$. The optimal quota is one with probability $1/20$ and two otherwise. The minimizing prior excludes just the placements where both singletons are deficient.

## A sufficient condition for any number of private guarantees

Write $R=e_{q-1}(a)/e_q(a)$ and $p_i=a_i e_{q-1}(a_{-i})/e_q(a)$ as in [the shared-slot game](SHARED.md). Decompose the actual guarantees as

$$
\ell_i=c+\sum_t \beta_t\mathbf 1\{i\in A_t\}
$$

where $\beta_t>0$ and each $A_t$ is a nonempty proper subset. For example, use the minimum guarantee for $c$ and consecutive positive gaps between sorted levels for $\beta_t$, taking the groups above each gap for $A_t$.

For each split $A_t,A_t^c$ compute the quantities in the theorem. Let $D_u$ be its suffix candidate for $C$ at $\alpha=0$, and $\mu_u$ the weighted mean of $r$ on that suffix using $w_r$. Thus $D_b=R$ and $\mu_b=\sum_{i\in A_t}p_i$. Put

$$
T_t=\min_{b<u\le d}\frac{D_u-R}{\mu_u-\mu_b}.
$$

The denominators are strictly positive. Also $D_u>R$ for $u>b$. Indeed at $\alpha=0$ the full set minimizes by the ordinary equalizer. With $u=b$ as the chosen minimizer, the saving equation gives $P_{b+1}<1$ since $R>f_b$ by $R=(\sum_r w_r f_r+w_d g_d)/\sum_r w_r$ and strict increase of $f$ (both classes are nonempty, so $b<d$). Thus all later tails are strictly below one, which by their formula makes every shorter suffix strictly worse.

In fact the threshold has a simpler form. At $\alpha=T_t$ the full set and some shorter suffix beginning at $j>b$ tie for the minimum. Use the full set for the quota law. Then $P_j=1$ by its formula, forcing $P_{b+1}=1$ by monotonicity. The saving equation at $b$ gives

$$
T_t=\frac{R-f_b}{\mu_b-b}\ \ge\ \frac{R}{\mu_b}.
$$

For the inequality, $f_0=0$ and convexity on the full range $0,\ldots,|A_t|$ give $b f_r\ge r f_b$ for $r\ge b$. Average and use $R\ge\sum_r w_r f_r/\sum_r w_r$.

**Corollary.** If $\sum_t\beta_t/T_t\le1$, the optimal saving is $H=L+R-\sum_i p_i\ell_i$.

**Proof.** With probability $\beta_t/T_t$ use the two-class group schedule for split $t$ at $\alpha=T_t$. Use the ordinary group equalizer for the remaining probability. These are parameters of group schedules, so no change to the actual prices or private quotas is needed. For the split schedule, $b$ still minimizes because its suffix candidates are $D_u-T_t\mu_u$. Hence on every exact deficiency set $I$ its mean unvisited effective price is

$$
R+T_t\bigl(|I\cap A_t|-\mu_b\bigr).
$$

Mixing gives $R+\sum_{i\in I}\ell_i-\sum_i p_i\ell_i$ since $|I|=\sum_i p_i=q$. The visited groups contribute at least $L-\sum_{i\in I}\ell_i$. The same surplus argument works in each component, proving the claim. $\square$

The sorted decomposition always covers the earlier balance condition. Indeed $\sum_t\beta_t/T_t\le\sum_i p_i(\ell_i-\min_j\ell_j)/R$, and balance says exactly that this last expression is at most one.

For example, take four unit-price pairs, a pair priced $2/3,4/3$, and a singleton priced two. Give each pair one private slot, the singleton none, and use $q=2$. All $a_i=1/2$, while the private guarantees are $1/2,4/9,0$ respectively. For the top five and top four groups both thresholds are $3/5$. The sum in the corollary is $(4/9+1/18)/(3/5)=5/6$, giving $S=328/135$. The earlier balance condition fails since $R-\sum_i p_i\ell_i=-2/135$ and the singleton's guarantee is zero.

## The best deletion bound with any number of levels

For an index set $I$ put $a(I)=\prod_{i\in I}a_i$ and $\ell(I)=\sum_{i\in I}\ell_i$. For a family $\mathcal F$ of $q$-subsets let $\partial\mathcal F$ consist of the distinct $(q-1)$-subsets obtained by one deletion.

**Proposition.** Among all nonempty families of physical exact placements, the smallest weighted deletion ratio is

$$
L+\min_{\mathcal F\ne\varnothing}
\frac{\sum_{D\in\partial\mathcal F}a(D)
-\sum_{I\in\mathcal F}a(I)\ell(I)}
{\sum_{I\in\mathcal F}a(I)} .
$$

Some minimizing family is closed under replacing any index with an absent index of equal or higher private guarantee. In particular, with two levels the search for this upper bound reduces to the suffixes in the theorem.

**Proof.** All physical placements with deficient set in $\mathcal F$ give the displayed ratio by the same deletion count as before. For an arbitrary physical family, write $t_I$ for the fraction of product weight retained among exact placements with deficient set $I$.

Within a group, product-weighted subsets of successive sizes can be coupled by containment. Indeed the probability that the last location is included increases with size by log-concavity of the elementary symmetric sums of the remaining locations. Use a common uniform draw for inclusion. If the decisions agree, couple the remaining subsets recursively. Otherwise the remaining sizes coincide and we use the same subset. Boundary decisions at sizes zero and full are deterministic. Consequently a family retaining fraction $t$ of a layer has lower shadow retaining at least fraction $t$ of the next smaller layer. The argument also applies when other groups are unchanged, by sampling those groups identically.

After dividing by $\prod_i E_{i,k_i}$, the physical shadow thus weighs at least

$$
\sum_I a(I)t_I(L-\ell(I))
+\sum_{|D|=q-1} a(D)\max_{I\supset D}t_I .
$$

The first sum accounts for private deletions and the second for deletions from deficient groups. This is the integral over $0<s\le1$ of the shadow mass for the complete families $\mathcal F_s=\{I:t_I\ge s\}$. The denominator $\sum_I a(I)t_I$ is the corresponding integral of their masses. This proves the formula.

Let $z$ denote the minimum after subtracting $L$, and choose a minimizing family of largest cardinality. Then every family, including the empty one, has nonnegative

$$
\Phi(\mathcal G)=\sum_{D\in\partial\mathcal G}a(D)
-\sum_{I\in\mathcal G}a(I)(z+\ell(I)),
$$

with equality at $\mathcal F$. Fix $\ell_j\ge\ell_i$. Collect all members containing $i$ and omitting $j$ whose replacements by $j$ are missing. Call this collection $\mathcal E$, and its replacements $\mathcal E'$. Every shadow set newly gained by adding $\mathcal E'$ contains $j$ and omits $i$, since deleting $j$ gives a set already covered. Replacing $j$ by $i$ sends it injectively to a shadow set lost on removing $\mathcal E$. Indeed any member covering the image must omit $j$ and its replacement by $j$ must be missing, or the new set was already covered.

Hence the gain in shadow weight is at most $a_j/a_i$ times the loss. The loss is at most $\sum_{I\in\mathcal E}a(I)(z+\ell(I))$ by nonnegativity of $\Phi(\mathcal F\setminus\mathcal E)$. The corresponding sum over $\mathcal E'$ is at least $a_j/a_i$ times that over $\mathcal E$. Therefore $\Phi(\mathcal F\cup\mathcal E')\le0$, contradicting maximal cardinality unless $\mathcal E$ is empty. $\square$

For fixed $z$, minimizing $\Phi$ is a finite minimum cut. Give each $q$-set profit $a(I)(z+\ell(I))$ and each shadow set cost $a(D)$. A positive profit gives a source edge and a negative profit gives a sink edge of its absolute value. Every shadow cost gives a sink edge. Direct edges of capacity exceeding all positive profits combined from each $q$-set to each of its deletions. The cut capacity equals total positive profit plus $\Phi$ after dropping unused shadow sets. A negative minimum $\Phi$ means that $z$ exceeds the optimum. This graph can be exponential in the number of groups.

This proposition optimizes a bound. Whether it is always attained for three or more levels remains open here.

## An exact recurrence when each full quota is one

Here the number of distinct guarantees is unrestricted. Consider a smaller game with one query per group. A query reveals whether the group is sound. Stop at $m-q$ sound results. On any fixed set $I$ of at most $q$ deficient groups the reward is $\ell_i$ for each queried sound group and $B_i=1/a_i$ for each unqueried group. Queried deficient groups contribute zero.

**Proposition.** The value of the smaller game is a lower bound on $S$, with equality whenever $h_i=1$ for every group.

**Computing the value.** Use states $(T,D)$ recording the disjoint sets of queried sound and deficient groups, with $|T|\le m-q$ and $|D|\le q$. Start with $y(\varnothing,\varnothing)=1$. At every state with $|T|<m-q$ split $y(T,D)$ into nonnegative variables $x_i(T,D)$ summing to $y(T,D)$ over unqueried $i$. Use the recurrence at each noninitial state

$$
y(T,D)=\sum_{i\in T}x_i(T\setminus\{i\},D)
       +\sum_{i\in D}x_i(T,D\setminus\{i\}),
$$

where variables at terminal parents are zero. For each fixed $I$ sum the terminal rewards times $y(T,D)$ over terminal states consistent with $I$, meaning $D\subseteq I$ and $T\cap I=\varnothing$. Maximize the minimum of these sums by linear programming.

Indeed the probability of reaching a given state is identical for all placements consistent with that state, since the same answers are seen along each path reaching it. The recurrence adds these probabilities over the possible last probes. Conversely querying proportionally to $x_i(T,D)$ at every reachable state realizes the recurrence for each placement. This uses at most $3^m$ states and avoids enumeration of the within-group bit patterns.

**Proof.** To obtain the lower bound use a full quota on each query and reduced quotas on the other groups as before. Now suppose $h_i=1$ throughout. Then $B_i$ is the total physical price in group $i$. Independently draw a distinguished location $v_i$ in each group with probability proportional to price. Against each fixed $I$, give each sound group the sole hit $v_i$ and each deficient group only misses.

One may restrict to distinct probes and immediate stopping at the certificate since every price is positive. Simulate any such physical policy by returning misses within a group until it probes $v_i$. At that instant query its status in the smaller game to supply the answer. All other locations are misses. A repeated physical probe can be answered from memory. The physical policy reaches its certificate exactly at the required number of sound results.

For a deficient group, the physical probe path is independent of $v_i$. Its expected saved price is therefore $B_i$ times the probability of no query, exactly the corresponding reward. For a sound group fix all other draws and the policy coins. Run the counterfactual path where the group returns only misses, extending the policy by a full scan on impossible histories. Let its probed locations in this group have total price $t$ and squared prices summing to $Q$, with remaining squared prices summing to $U$. Write $B=B_i$. The query occurs with probability $t/B$. Until the distinguished location is reached the actual path agrees with this counterfactual one. Thus the mean physical bill for the group is at least

$$
t-\frac{t^2-Q}{2B}
\ \ge\ \frac{t}{B}(B-\ell_i).
$$

The first expression subtracts the expected later probes avoided on finding the hit, using the sum of pairwise products of prefix prices. The inequality uses $\ell_i=(B^2-Q-U)/(2B)$ and $U\le(B-t)^2$, since the slack times $2B$ is $t(B-t)+(1-t/B)Q-tU/B$. Hence the smaller game's expected reward dominates the physical saving on the stated distribution for every $I$. Taking a worst-case $I$ proves the reverse bound. $\square$

## Checks

Run `python3 -B -m unittest -v test_levels8.py` from this directory. The [rational checks](test_levels8.py) use the within-group probe and shadow helpers from [the shared-slot tests](test_shared8.py). They cover the quotas, visited sets, exact and surplus placements, a three-level mixture, the closed threshold, every nonempty physical family on a small three-level panel, and distinguished-location prefix costs. The [linear program](GROUPS.md) implements the reduced game and audits its distribution over terminal states.
