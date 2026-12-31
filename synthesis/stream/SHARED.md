# Shared quotas and the price of an unknown crossing

These results concern two distinct decisions. In the first, a validator chooses examples to inspect at a single checkpoint. In the second, it buys whole score snapshots to detect the first passing checkpoint. Both prices are abstract inspection units. Neither result predicts a change in elapsed training time.

## 1. Several shared miss slots

Use the inspection model from [the single-slot game](../sequential/MATROID.md). Group $i$ contains $n_i$ locations and has $0\le k_i<n_i$ private miss slots. There are $m\ge2$ groups and $1\le q<m$ additional slots shared by all groups. **Each group can use at most one shared slot.** If $d_i$ is its hidden number of misses, the promise is

$$
d_i\le k_i+1,\qquad \sum_i(d_i-k_i)_+\le q.
$$

Call a group deficient if $d_i=k_i+1$ and sound otherwise. With $h_i=n_i-k_i$, the searcher must physically inspect $K=\sum_i h_i-q$ hits. Locations have arbitrary positive prices $c_v$. The adversary fixes the bits before the searcher randomizes. Write $S$ for the largest guaranteed expected saving from a full scan.

Let $e_s(z)$ denote the elementary symmetric sum of degree $s$, with $e_0=1$ and $e_{-1}=0$. Put $x_v=1/c_v$, $E_{i,s}=e_s(x\text{ in group }i)$ and

$$
\ell_i=\frac{E_{i,k_i-1}}{E_{i,k_i}},\qquad
a_i=\frac{E_{i,k_i+1}}{E_{i,k_i}},\qquad L=\sum_i \ell_i .
$$

For the vector $a$ over groups define

$$
R=\frac{e_{q-1}(a)}{e_q(a)},\qquad
p_i=\frac{a_i e_{q-1}(a_{-i})}{e_q(a)},\qquad
\delta=R-\sum_i p_i\ell_i .
$$

Here $a_{-i}$ omits coordinate $i$. The $p_i$ are the inclusion probabilities of a product-weighted $q$-subset and sum to $q$.

**Theorem 1.** The saving satisfies

$$
L+z\le S\le H=L+\delta,\qquad
\sum_i p_i(\ell_i+z/q)_+=R .
$$

The equation defines a unique real $z$ since the left side increases strictly once positive. In particular $S=H$ if $\ell_i+\delta/q\ge0$ for every group. This includes all $\delta\ge0$ and all equal $\ell_i$, even for unequal $a_i$. With $q=1$ the lower bound recovers the exact one-slot value. For multiple slots the condition is sufficient and can fail even when $S=H$.

**Upper bound.** An exact placement has $q$ deficient groups and every other group at its private capacity. Assign mass $\prod_{v\in D}x_v$ to each such miss set $D$. Their total mass is $e_q(a)\prod_i E_{i,k_i}$. For fixed coins and an uninspected location $v$ at the certificate, the mass times its saved price is the mass of $D\setminus\{v\}$. This smaller set can contribute at most once. On that set, the same responses through the certificate would identify all $K$ hits of the original exact placement. They uniquely determine $D$, and hence the deleted element.

The distinct smaller sets have either $q-1$ deficient groups and every other group full to private capacity, or $q$ deficient groups and one other group a miss below its private capacity. All such sets extend to exact placements. After dividing by $\prod_i E_{i,k_i}$ their mass is

$$
e_{q-1}(a)+\sum_{|I|=q}\left(\prod_{i\in I}a_i\right)\sum_{i\notin I}\ell_i .
$$

Normalizing proves the upper bound for every randomized policy.

**Static order used twice.** For a target of $t$ hits with prices $w$, draw a first block of $t$ locations with probability proportional to the product of their prices. Visit that block in any fixed order and shuffle the remaining locations uniformly. On each fixed placement of exactly $t$ hits the expected price left after finding them is $e_{t+1}(w)/e_t(w)$. This is [Lidbetter's strategy](https://epubs.siam.org/doi/10.1137/120893938), with an [explicit derivation in Section 6, equations (3)–(4)](https://arxiv.org/abs/2502.10551). To see the equality, exchange the actual hit set and the first block. Their union must be inspected and the remaining locations have equal inclusion probabilities determined by the union size. Averaging over the actual hit set with the product law gives the ratio for any fixed order, since skipping a location contributes the weight of the enlarged hit set with that location last. Thus averaging over the first block gives the same ratio on each fixed placement. Zero required hits save everything. Additional hits cannot delay a fixed target in a fixed order.

Inside each group use this order independently for its requested quota, exhausting the group on a shortfall. By complementation the guaranteed savings are $\ell_i$ for $h_i$ hits in a sound group and $1/a_i$ for $h_i-1$ hits in any group. Also $1/a_i\ge\ell_i$ by log-concavity of the elementary symmetric sums.

**Lower bound.** Choose the final group $j$ with probability

$$
\pi_j=\frac{p_j}{R}(\ell_j+z/q)_+ .
$$

On the other $m-1$ groups sample the static order above with prices $1/a_i$ and target $m-q$ sound groups. Append $j$. In this group order request $h_i$ hits or exhaustion until $m-q$ sound groups have been found. Request $h_i-1$ in all remaining groups. Stop at the global certificate. The first phase identifies sound groups by success at their full quota. There are at least $m-q$ of them. The sum of the default quotas $h_i-1$ plus these $m-q$ extra hits equals $K$.

First suppose exactly $q$ groups are deficient, with index set $I$. The full-quota phase saves at least $L-\sum_{i\in I}\ell_i$ in expectation within its sound groups. Its remaining suffix consists entirely of deficient groups. If $j\notin I$ this suffix is empty. If $j\in I$ the expected suffix saving, including $j$, is

$$
B_j=\frac1{a_j}+\frac{e_{q-2}(a_{-j})}{e_{q-1}(a_{-j})}=\frac{R}{p_j}.
$$

The second term applies the static order formula to the other groups and complements. Thus the guaranteed expected saving is at least

$$
L-\sum_{i\in I}\ell_i+\sum_{j\in I}\pi_j B_j
=L-\sum_{i\in I}\ell_i+\sum_{j\in I}(\ell_j+z/q)_+\ge L+z .
$$

For fewer deficiencies, fix any extension to $q$ deficient groups independently of the order. For the same group order the real suffix starts at least as early as the extended one. Each former sound group moving into the suffix has conditional expected saving at least $1/a_i\ge\ell_i$. Each formerly deficient group in the prefix had guaranteed saving zero. Every old suffix guarantee remains valid. This comparison concerns conditional expected savings, so no coupling of different within-group quota orders is needed. The argument proves the bound including surplus hits. When $\ell_i+\delta/q\ge0$ for every group, the equation gives $z=\delta$ and the bounds match. $\square$

### One exceptional group

Suppose that $\ell_i=\ell$ for every group except possibly $j$. The $a_i$ remain arbitrary. Put $R_s=e_{s-1}(a_{-j})/e_s(a_{-j})$ for $0\le s\le m-1$ and define

$$
D_0=R_q-q\ell,\qquad D_1=R_{q-1}-(q-1)\ell-\ell_j.
$$

**Corollary.** Without any balance condition,

$$
S=L+\min(D_0,\delta),\qquad \delta=(1-p_j)D_0+p_jD_1 .
$$

**Proof.** The decomposition follows by expanding the symmetric sums. Restrict the upper-bound prior to exact placements where $j$ is sound. Its shadow has the same two types as before, now with deficient groups restricted to the other $m-1$. Every configuration of the first type extends since $q\le m-1$. This gives $S\le L+D_0$.

On the ordinary groups alone, with $s$ possible deficiencies, use the static group order at prices $1/a_i$ with target $m-1-s$ sound groups. Use the same full then reduced quotas. With exactly $s$ deficient groups it saves at least $(m-1-s)\ell+R_s$, and the suffix argument covers fewer. This includes $s=0$ and $s=m-1$.

Try $j$ first at full quota. If sound, use this ordinary policy with $s=q$. If deficient use $s=q-1$. Relative to $L$ the two guarantees are $D_0,D_1$. If $D_0\le D_1$ this suffices.

Otherwise consider putting $j$ last. Order the ordinary groups for $s=q-1$ and seek $m-q$ sound groups across the full list, using reduced quotas thereafter. When $j$ is deficient it lies in the suffix and the guarantee is $L+D_1+1/a_j$. When sound it saves at least $\ell_j$ and at least $m-1-q$ ordinary groups are sound, each saving at least $\ell$. Thus in this case the guarantee is $L+D_0-R_q$. Use the last position with probability

$$
\theta=\frac{D_0-D_1}{R_q+1/a_j}
$$

and the first otherwise. This is at most one by $\ell_j\le1/a_j$ and $R_{q-1},\ell\ge0$. Since $p_j=R_q/(R_q+1/a_j)$, the two guarantees average to $L+\delta$ for either status. $\square$

**Two examples.** Take $q=2$ and $n$ ordinary pairs of unit price with one private slot each. Add a singleton of price two with no private slot. Ordinary groups have $\ell=1/2$, the singleton has $\ell_j=0$, and every $a_i=1/2$. For $n=5$ the balance condition fails since $\delta=-1/30$. Yet choosing the singleton last with probability $1/30$ and first otherwise attains $S=H=37/15$. For $n=6$ one should put the singleton first. Here $S=14/5$ and $H=59/21$, a strict gap of $1/105$.

## 2. Exact cost of bidding with a shared fixed charge

The calendar in [the snapshot lower bound, Theorem 5](../sequential/EXPIRY.md) leads to a variant of online bidding. A threshold $T\in(0,1]$ is fixed before the private coins. Submit increasing bids in $(0,1]$ until one meets or exceeds $T$. Each bid reveals only whether it succeeded. For some known $h\ge1$, the total cost is $h$ plus the sum of bids through success. The optimum knowing $T$ pays $h+T$. Compare expected cost at each fixed $T$ to that optimum and take the supremum. We require success with probability one at every threshold. Thus a randomized rule is a distribution over finite increasing lists ending in one, by following the path for $T=1$.

**Theorem 2.** The exact deterministic ratio is $1+t$ where $ht(1+t)=1$ and $t>0$. The exact randomized ratio is

$$
\lambda=\frac1{1-\eta}=\frac2{1+b^2},\qquad
\eta=\frac{1-b^2}{2},\qquad h\eta=\frac{1+2b^3}{6}-\frac{\eta^2}{2},
$$

where $7/10<b<1$. At $h=1$ the defining polynomial is $3b^4-8b^3-18b^2+11=0$, giving $\lambda\approx1.3363088553$. This strictly exceeds $4/3$ since the polynomial decreases through zero before $1/\sqrt2$. For every $h\ge1$ existence and uniqueness follow since $h\eta$ decreases from a value exceeding the right side at $7/10$ to zero at one, while the right side strictly increases. In particular $0<\eta<b$.

**Deterministic proof.** Bidding $ht$, then one if necessary, attains the ratio since $ht=1/(1+t)$. Suppose a rule achieves $1+u$ with $0\le u<1$. A single bid forces $1\le uh$ as $T$ decreases to zero. Otherwise let $x$ be the penultimate bid and $y$ its predecessor, using zero when absent. By taking thresholds just above $y$ and $x$ and dropping earlier costs, we obtain $x\le u(h+y)$ and $1\le u(h+x)-y$. Therefore $1\le hu(1+u)+(u^2-1)y\le hu(1+u)$, giving the lower bound.

**Randomized strategy.** For $0\le x\le\eta$ put $w(x)=\sqrt{b^2+2x}$. The first bid $X$ has density $\lambda/w(x)$ on $(0,\eta)$ and $\lambda$ on $(\eta,b)$, zero elsewhere. The mass is $\lambda[(1-b)+(b-\eta)]=1$ by changing variables to $w$. For $X<\eta$ the next bid is $w(X)$, then one if necessary. For $X\ge\eta$ the next bid is one. Stop on success in each case.

By the same substitution,

$$
\mathbb E X=\lambda\left[\int_b^1\frac{w^2-b^2}{2}\,dw+
\int_\eta^b x\,dx\right]
=\lambda\left[\frac{1+2b^3}{6}-\frac{\eta^2}{2}\right]
=(\lambda-1)h.
$$

At threshold $T$ the expected second bid paid is $\lambda\min(T,b)$ because the next bid times the density of the first is constant over $(0,b)$. For $X<\eta$, the unconditional mass of the second-bid locations $w(X)$ has density $\lambda$ on $(b,1)$. The third bid of one is incurred when such a location falls below $T$, costing $\lambda(T-b)_+$ in expectation. The expected total equals $\lambda(h+T)$ for every threshold.

**Matching adversary.** Put $g=b+\eta$. Define a potential $V$ and threshold survival function $Q(x)=\Pr(T>x)$ by

$$
V(x)=
\begin{cases}
g-x & 0\le x\le b,\\
(1-x)(b+(1-x)/2) & b\le x\le1,
\end{cases}\qquad
Q(x)=
\begin{cases}
1+b-w(x) & 0\le x\le\eta,\\
V(x) & \eta\le x\le1 .
\end{cases}
$$

Both pieces agree at each join, and $Q$ decreases continuously from one to zero. For $0\le x<y\le1$ we claim

$$
yQ(x)\ \ge\ V(x)-V(y).
$$

* If $y\le b$, it suffices that $Q(x)\ge1-x/b$. For $x\le\eta$ use $w(x)-b=2x/(w(x)+b)\le x/b$. For $\eta\le x\le b$ the left side has slope $-1$, greater than $-1/b$.
* If $y\ge b$ and $x\le\eta$, the slack $V(y)+yQ(x)-V(x)$ is $(y-w(x))^2/2$.
* If $y\ge b$ and $x\ge\eta$, then $Q(x)=V(x)\le b$ and $V(y)\ge b(1-y)$, proving the inequality.

For a deterministic list $0=x_0<x_1<\cdots<x_r=1$, expected cost against this prior is at least

$$
h+\sum_{i=1}^r [V(x_{i-1})-V(x_i)]=h+g
$$

since the bid $x_i$ is paid with probability $Q(x_{i-1})$. The bound survives mixing lists. Each list used by the proposed strategy has equality at every step. The first bid is at most $b$, every intermediate step from $x<\eta$ goes to $w(x)$, and the transition to one starts at or above $\eta$. Averaging the strategy's pointwise cost thus gives $h+g=\lambda(h+\mathbb E T)$. No rule can have a smaller worst-case ratio. $\square$

### Consequence for first-crossing validation

On successful paths in the unrestricted score-replacement model with one column update per step, post-anchor unit column prices, zero setup charge and full snapshots, every universally correct randomized rule has worst-case expected ratio at least $1.3363088553\ldots$ relative to the best hindsight schedule that certifies every skip. This is a **lower bound only** on the full problem.

Use $h=1$ and the [calendar and extraction in Theorem 5](../sequential/EXPIRY.md). For clarity, there are $n$ failing truths and a static champion, with every row required. Before first updating truth $i$ the calendar rewrites the first $n\min(i+1,n)$ of $n^2$ dummy columns. Then, after all first truth updates, it rewrites every dummy before all second truth updates. Each truth succeeds upon its first update except truth $k$, which succeeds on its second. Dummies stay irrelevant. The anchor certifies failure until the first update of truth $n$. A snapshot at the first update of $k$ certifies failure through the step before its second update. These two purchases give $\mathrm{OPT}_k\le1+k/n+3/n$ in units of $n^2$ column purchases.

Fix coins and follow the reference where all first truth updates succeed. Start at $x_0=0$. After $x_{i-1}$ select the first reference snapshot at which the number $j$ of first truth updates exceeds $nx_{i-1}$ and put $x_i=\min(j+1,n)/n$. End at one, necessarily reached by the reference pass. Each selected snapshot interval contains the full dummy block before its $j$th truth update, since successive selected indices differ by at least two. The aggregate purchases in that interval thus cost at least $x_i$. On trajectory $k$ the observations before the selected snapshot with the first $nx_i\ge k$ coincide with the reference. This purchase is already committed, and the entire last dummy block still has to be paid for by success. Hence the bill is at least one plus the sum of bids through that selected snapshot. Zero-error correctness holds simultaneously on these finitely many paths outside a null set of coins.

Draw $T$ from the adversary in Theorem 2 independently of the coins and set $k=\lceil nT\rceil$. Since the bids are multiples of $1/n$, the stopping bid is unchanged. Expected cost is at least $1+g$, and mean optimum is at most $1+\mathbb E T+4/n$. Some fixed trajectory has expected ratio at least their quotient. Letting $n$ grow gives $\lambda$. The bidding upper bound shows that using only these extracted costs against the comparator $1+T$ cannot improve this constant. Theorem 3 changes the family of calendars and obtains a stronger lower bound. The general snapshot upper bound remains two.

## 3. Chaining snapshot deadlines

A validator sees the entire score table only when it buys a snapshot. An early purchase can reveal an error that certifies failure through the next deadline. It can also turn out that the current deadline is the first pass. Both outcomes matter when we price a sequence of these choices.

Use the [unrestricted score-replacement model and certified hindsight comparator](../sequential/EXPIRY.md). The failing anchor is supplied, the column calendar is known, and unseen replacements are arbitrary. Each step replaces one column. Each snapshot costs the number of distinct columns replaced since the previous snapshot, with zero setup charge. The validator must certify each skipped checkpoint from its preceding table and buy at the first pass.

**Theorem 3.** Over all finite calendars and successful trajectories the supremum of post-anchor cost divided by the minimum certified hindsight cost is at least

* $\sqrt{2}$ for every universally correct zero-error randomized rule, taking expected cost separately on each fixed trajectory,
* $1+u_\star=1.754877666\ldots$ for every universally correct deterministic rule, where $u_\star>0$ solves $u_\star^2(1+u_\star)=1$.

These are lower bounds. The greedy upper bound of two still applies. The shared-charge game in Theorem 2 charges a fixed amount even at its highest threshold. Here an inactive stage ends the search without that extra charge. An active stage can lead to another unknown threshold.

### Calendar and feasible hindsight cuts

Choose $m\ge1$, $n\ge2$ and $0<r<1$. Put $a_i=r^{m-i}$ for $0\le i\le m$, so $a_m=1$ and $a_{i-1}=r a_i$. Divide every bill by $n^2$.

Give each of $mn$ truth classes $A_{i,j}$ and one sentinel class its own row. Require every row to be correct. In each row a static champion scores one, the truth scores two when correct and zero when wrong, and all other scores are minus one. Initially only the sentinel is wrong. Add $n^2$ dummy columns without truth rows. All dummy replacements leave their entries at minus one. Truth replacements change at most their own row.

The following calendar is identical on every trajectory. Every listed column replacement occupies a separate step.

In stage $i=1,\ldots,m$, for $j=1,\ldots,n$ in order rewrite the first
$$
   \left\lceil n^2a_i\max\left(r,\frac{\min(j+1,n)}n\right)\right\rceil
$$
dummy columns, then replace $A_{i,j}$. End each stage with repairs. Stage 1 repairs the sentinel. Stage $i>1$ repairs $A_{i-1,1},\ldots,A_{i-1,n}$ in order. A repair sets the truth to correct. After the last stage rewrite all $n^2$ dummies, then repair $A_{m,1},\ldots,A_{m,n}$ in order.

An active stage $i$ introduces exactly one new error at $A_{i,k_i}$, with $1\le k_i\le n$. An inactive stage introduces none. The stages are active until the first inactive stage, if any. Later stages may all be inactive. At the start of each reached stage, exactly one old error persists until the repairs at the end of that stage. Thus an inactive stage passes **at the repair of that old error**, possibly before the repair list ends. An active stage still has its new error after all repairs. If every stage is active, the pass is at repair $k_m$ after the final dummy block.

A hindsight schedule buys at the introduction of each new error and at the first pass. At the anchor the sentinel cannot recover before its repair. At each active cut the newly observed error cannot recover until its own repair after all the next stage's introductions, or after the final dummy block. These facts certify every skip.

For an active stage choose any $T_i$ in the closed cell $[(k_i-1)/n,k_i/n]$ to price its cut. The integer $k_i$ determines the actual trajectory. Let $P$ sum the following charges over the path.

In this accounting an active stage contributes $a_i\max(r,T_i)$ and a reached inactive stage contributes $a_i$. Add one for the final block if all $m$ stages are active.

The hindsight optimum satisfies
$$
\mathrm{OPT}\le P+\varepsilon_{m,n},\qquad
\varepsilon_{m,n}=\frac{4m}{n}+\frac{m+1}{n^2}.
$$
Indeed the dummy sets are nested prefixes. Even the first block of stage $i$ contains all dummies touched in stage $i-1$, including those after the preceding cut. The dummy charge up to an active cut exceeds the displayed amount by at most $2/n+1/n^2$ from rounding the index and the block size. An inactive stage needs at most $1/n^2$ of rounding. The final full block covers all leftovers. The entire calendar has only $2mn+1$ nondummy replacements.

### Disjoint charges from the rule's actual snapshots

Fix the coins and a prefix of active stages. Consider the reference that is inactive in the current stage $i$. Its pass forces a purchase after the stage's $n$ introductions. Count only purchases whose times lie strictly after the previous stage's end and at or before this reference pass. At such a purchase let $j$ count current-stage introductions so far, including the current step.

Start with $x_0=0$. After $x_{l-1}$ select the first purchase with $j>nx_{l-1}$, setting $x_l=\min(j+1,n)/n$. Stop when $x_l=1$. This gives a strictly increasing list ending at one. The first selected interval, starting at the stage boundary, contains the entire dummy block just before its $j$th introduction. Each subsequent interval from one selected purchase to the next has the same property. The selected indices increase by at least two, even if the previous purchase fell partway through the next dummy block.

Take each interval open on the left and closed on the right. The total price of purchases ending in it is at least $a_i x_l$. Their acquired column sets together cover every column changed inside the interval. The first purchase may reach back across the stage boundary, which only enlarges its set. **No boundary purchase is assumed.** Each charged purchase belongs to just one interval, assigned by its ending time.

On an active path, use the list through the first $nx_l\ge k_i$. Every reference observation before this selected purchase has $j\le nx_{l-1}<k_i$. The same observations therefore occur on the active path, and the purchase itself is already committed. This also covers $k_i=n$ and a bid rounded up to one before the final introduction. On an inactive path use the entire list. The extracted charges from different stages use disjoint purchase times. When all stages are active, the final dummy block comes after all charged intervals and costs at least one more by the pass.

There are finitely many paths for fixed $m,n$, including every reference used here. A zero-error rule is correct on all of them simultaneously outside a null set of coins.

### Randomized lower bound

Take $r<p<1$. Draw the $T_i$ independently and uniformly in $(0,1)$ before the rule's private coins. A reached stage is active if $T_i\le p$, with $k_i=\lceil nT_i\rceil$, and inactive otherwise. Conditional on the earlier stages and the coins, the reference list is independent of $T_i$. A bid $x_l$ is charged whenever $T_i>x_{l-1}$, including inactive outcomes. Hence the conditional expected bill attributed to this stage is at least
$$
a_i\sum_l x_l(1-x_{l-1})\ge a_i\sum_l(x_l-x_{l-1})=a_i .
$$
The conditional mean of its charge in $P$ is
$$
a_i\left(1-p+\int_0^p\max(r,t)\,dt\right)
=a_i\left(1-p+\frac{p^2+r^2}{2}\right).
$$
Stage $i$ is reached with probability $p^{i-1}$. Put $S_m=\sum_{i=1}^m p^{i-1}a_i$. The last full block is charged with probability $p^m$. Some fixed trajectory has expected ratio at least the ratio of mean costs, hence at least
$$
\frac{S_m+p^m}{[1-p+(p^2+r^2)/2]S_m+p^m+\varepsilon_{m,n}} .
$$
First let $n$ grow for fixed $m$. Since $S_m=(p^m-r^m)/(p-r)$, letting $m$ grow then gives
$$
\frac{1+p-r}{1-r+(p^2+r^2)/2}.
$$
At $p=1/\sqrt{2}$ and $r=1-p$ this is $\sqrt{2}$. The prior is independent of the coins. The fixed trajectory witnessing the ratio may depend on the rule.

### Deterministic lower bound

Fix $0<u<u_\star$, put $\lambda=1+u$ and $r=u/\lambda^2$. Use surplus equal to the extracted charges minus $\lambda P$. We construct a bad path for each deterministic rule by backward induction over the remaining stages. All choices can be made by replaying that rule on the fixed calendar before execution.

With no stages left after an active prefix, the final block gives normalized surplus $h_0=-u$ in units of $a_m=1$. Suppose that after any activation of stage $i$ we can choose a continuation giving surplus at least $a_i h$, with $h\ge-u$. We need this guarantee even when a future purchase has already been scheduled, which the stage extraction allows. In the reference list for stage $i$ let $y$ be the penultimate bid, or zero if there is only one bid.

* If $y\ge r$, stopping with an inactive stage gives surplus at least $y-u$ in units of $a_i$. Activating with $k_i=ny+1$ forces the last bid. Price the active cut at its lower endpoint $T_i=y$. Including the continuation gives at least $1+y-\lambda y+h=1-uy+h$. The larger of $y-u$ and $1-uy+h$ is at least $1-u+h/\lambda$, by intersecting these two lines.
* If $y<r$, take $k_i=\lceil nr\rceil$ and $T_i=r$. The last bid is forced, giving at least $1-\lambda r+h$. This is at least $1-u+h/\lambda$ because $r=u/\lambda^2$ and $h\ge-u$.

Returning to units of $a_{i-1}=r a_i$, the guaranteed surplus with $j+1$ stages left therefore obeys
$$
h_{j+1}=\frac{1-u+h_j/\lambda}{r}.
$$
The affine map has slope $1/(r\lambda)>1$. Direct substitution gives $h_1-h_0=(1-u^2-u^3)/u>0$. Thus each increment grows geometrically, preserving $h_j\ge-u$, and some finite $m$ gives $h_m>0$. Choose that $m$ and then take $n$ large enough that $\lambda\varepsilon_{m,n}<a_0h_m$. The actual bill exceeds $\lambda\,\mathrm{OPT}$ on the constructed path. Sending $u$ up to $u_\star$ proves the deterministic bound. $\square$

### Checks on chained calendars

Run `python3 -B -m unittest -v test_chain8.py` from this directory. The [tests](test_chain8.py) construct small calendars one replacement at a time, replay errors and repairs, check admissible hindsight cuts, and compute the optimal hindsight and causal schedules by dynamic programming over actual snapshot times. The causal calculation groups trajectories by the table observed at each purchase. It permits cuts inside dummy blocks and never rounds snapshots to bids. Finite checks can expose mistakes and do not prove the asymptotic bounds.

## Sources, priority and verification

* **Multiple targets.** [Lidbetter (2013)](https://epubs.siam.org/doi/10.1137/120893938) supplies the unconstrained unequal-price equalizer. In Theorem 1 the proposed contribution is the distribution of the last group that compensates for the private guarantees, together with the exceptional-group solution. [Lidbetter and Lin, Example 6](https://arxiv.org/abs/1710.05332) consider a game allowing repeat searches of a box containing several objects. Here each location contains one fixed bit and the group prices in the ordering rule measure expected savings from reducing a quota. [Ghuge, Moondra and Singh](https://arxiv.org/abs/2604.02611) address certification under a specified correlated law, including approximation for matroid spanning. The demand here is a fixed number of observed hits, and the guarantee is against each placement.
* **Matroid background.** The [earlier characterization](../sequential/MATROID.md) concerns a particular coupling between the two highest independent-set layers. In the free extension this is a covering coupling for conditioning on the new element. [Pemantle and Peres, Definition 2.1 and Proposition 2.2](https://arxiv.org/abs/1108.0687) give the general stochastic covering property and a sufficient Rayleigh-type condition. [Huh, Schröter and Wang, Theorem 6 and Definition 20](https://arxiv.org/pdf/1806.02675) treat a pair of free elements and supply an example used in the single-slot analysis. The distinction in the characterization is the equivalence to a minimax inspection value at **all** positive price vectors. Theorem 1 here avoids assuming a general coupling and need not give equality outside the stated regimes.
* **Online bidding.** [Chrobak, Kenyon, Noga and Young, Theorems 1–2](https://arxiv.org/abs/cs/0504103) give the classic ratios $4$ and $e$ with objective equal to the sum of bids. [Epstein and Levin (2010)](https://doi.org/10.1016/j.ipl.2010.03.016) bound the number of largest bids charged. Here every bid is charged and both parties also pay one common amount at least as large as the largest admissible bid. Adding that amount changes the competitive ratio. Rescaling the bids alone does not remove it. The inequality for the potential is the continuous analogue of the ordinary bidding dual. The contributions considered here are the explicit optimizing distributions with the common charge and the new chain of snapshot calendars. The [comparison of objectives](PRIOR.md) discusses related service problems. In [joint replenishment with hidden deadlines](https://doi.org/10.4230/LIPIcs.ICALP.2026.77) an order may choose the types served. Here every changed column is charged and the last observation determines the next deadline.

Targeted searches for restricted hiding, multiple-object search, weighted matroid certification, stochastic covering, bounded online bidding and fixed charges did not locate these exact statements. The comparison uses the displayed passages or abstracts, and the 2013 strategy was checked against the author's derivation. This is a partial literature check. Alternative formulations and inaccessible texts remain possible sources of overlap.

Run `python3 -B -m unittest -v test_shared8.py` from this directory. The [tests](test_shared8.py) enumerate small exact and surplus placements, physical probe orders and distinct deletion shadows using rational arithmetic. They also check the bidding inequalities on rational grids, compare numerical replay to the formula, minimize cost over discretized lists by shortest paths and independently price the small snapshot calendars without extracting bids. Finite tests can expose mistakes but cannot establish either theorem.
