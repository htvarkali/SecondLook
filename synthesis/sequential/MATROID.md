# When is the shadow bound exact for a matroid?

A searcher must inspect $K$ hits among $n$ locations at positive prices $c_i$. As in the [hierarchical game](HIERARCHY.md), any $K$ observed hits suffice and the adversary fixes the bits before the searcher's randomization. Now the possible miss sets are all independent sets of a matroid $M$ of rank $r=n-K$. Its maximum independent sets, called bases, correspond to placements with exactly $K$ hits. We characterize equality in the shadow bound for **all** price vectors on a given matroid, then solve a family where equality can fail even at unit prices.

Write $x_i=1/c_i$, $x(D)=\prod_{i\in D}x_i$ and $A_j=\sum_D x(D)$ over independent sets of size $j$. Write $\mu_j(D)=x(D)/A_j$ on this layer. Let $V$ be the minimax expected bill and put

$$
S=\sum_i c_i-V,\qquad H=A_{r-1}/A_r .
$$

Thus $S$ is the largest guaranteed expected saving from a full scan. At rank zero put $H=0$. Then $S=0$ as every item must be inspected.

## From a search policy to a coupling

For a nonempty collection $\mathcal F$ of bases write $\Gamma\mathcal F$ for its lower shadow, the distinct sets obtained by dropping one element from a member. At positive rank,

$$
S\le \frac{\sum_{D\in\Gamma\mathcal F} x(D)}{\sum_{B\in\mathcal F} x(B)}
= H\frac{\mu_{r-1}(\Gamma\mathcal F)}{\mu_r(\mathcal F)} .
$$

Indeed, on miss set $B$ an uninspected location $i$ must be a miss because all $K$ hits are required. Its weighted contribution is $x(B)c_i=x(B\setminus\{i\})$. For fixed coins a particular $D$ can contribute at most once. Running on miss set $D$ would give exactly the same answers up to the certificate, and those $K$ observed hits uniquely determine the original $B$. Summing and averaging proves the bound. For all bases together, every independent set of size $r-1$ occurs in the shadow by extension, so $S\le H$.

**Theorem 1.** For a fixed positive-rank matroid the following conditions are equivalent.

* For every positive price vector, $S=H$.
* For every positive weight vector, the laws $\mu_{r-1}$ and $\mu_r$ admit a joint sample $(D,B)$ with $D\subset B$ almost surely.
* For every positive weight vector and every location $i$, its inclusion probabilities satisfy $s_i=\mu_{r-1}(i\in D)\le p_i=\mu_r(i\in B)$.
* In the free extension of $M$ by a new element $f$, membership of $f$ in a product-weighted random basis is nonpositively correlated with membership of each original element, for all positive weights.

**Proof.** If equality holds, choose an optimal policy, which exists since the game has finitely many deterministic decision trees. It may stop at the certificate. Let $u(B,i)$ be the probability it leaves $i$ uninspected on miss set $B$. For $D=B\setminus\{i\}$ assign mass

$$
P(D,B)=\frac{x(B)c_i u(B,i)}{A_{r-1}} .
$$

Other pairs get zero. By the shadow argument each row sums to at most $\mu_{r-1}(D)$. The guarantee gives a column sum at least $x(B)H/A_{r-1}=\mu_r(B)$. Both bounds sum to one, so all inequalities are equalities. This is the required coupling. It implies the inclusion inequalities immediately.

The bases of the free extension are the old bases and the sets $D\cup\{f\}$ for $D$ independent of size $r-1$. Conditioning on absence or presence of $f$ gives the two layer laws, so the last two conditions are equivalent.

To prove sufficiency, the all-weights inclusion condition passes to **every minor**. To delete an element whose deletion preserves rank, send its weight to zero. Both layer laws converge to the corresponding deletion laws since their normalizers retain positive constant terms. To contract a nonloop when $r\ge2$, send its weight to infinity. Both laws concentrate on sets containing that element. Removing it gives exactly the top two layers of the contraction, since independent sets containing it correspond to independent sets after contraction. At rank one this contraction has rank zero and needs no inequality. Deleting a coloop is equivalent to contracting it, and contracting a loop is equivalent to deleting it. Thus repeated limits cover all cases.

The [hierarchical policy](HIERARCHY.md) now works without the nesting assumption. A hit deletes the location and a miss contracts it. Probe a loop as a certain hit and omit a coloop, whose price is saved even on surplus placements. Otherwise the two child saving ratios after a hit and a miss are $H_i^+=H(1-s_i)/(1-p_i)$ and $H_i^-=Hs_i/p_i$. Their difference $\Delta_i$ is nonnegative. If any difference vanishes, choose that location since either branch retains $H$. Otherwise probe proportionally to $1/\Delta_i$. With $W=\sum_i 1/\Delta_i$, induction on the residual matroid guarantees at least $H+(r-|D|)/W$ on miss set $D$ in this last case. The boundary cases and the induction use only extension to bases and the displayed inequalities in the minors. This attains $H$. $\square$

For a **single** weight vector, equality still implies a coupling and the inclusion inequalities. Sufficiency above uses the all-weights hypothesis to pass to the minors. A violation at even one location gives a quantitative obstruction. Take $\mathcal F$ to be the bases omitting that location. If $s_i>p_i$, deletion has full rank and its shadow consists of all size-$(r-1)$ independent sets omitting $i$. Hence

$$
S\le H\frac{1-s_i}{1-p_i}<H .
$$

## A positive class with overlapping constraints

A rank-$r$ matroid is called paving when every set of size below $r$ is independent. For instance, on the seven nonzero binary triples, take a basis to be any three distinct triples whose bitwise sum modulo two is nonzero. These are the bases of the binary vector matroid of rank three. The excluded triples are intersecting lines, each imposing a cap of two misses.

**Theorem 2.** Every positive-rank paving matroid satisfies the four equivalent conditions. The inclusion inequality $s_i<p_i$ is strict for each nonloop at every positive weight vector.

**Proof.** Compare coefficients in

$$
A_r A_{r-1}(p_i-s_i)
=\sum_{B,D} x(B)x(D)
\left(\mathbf{1}\{i\in B\}-\mathbf{1}\{i\in D\}\right)
$$

over bases $B$ and independent $(r-1)$-sets $D$. Within one monomial the doubled variables specify $J=B\cap D$, and the variables of exponent one specify the symmetric difference. Consider a negative pair, so $i\in D\setminus B$. The unique circuit in $B\cup\{i\}$ has size at least $r$, since smaller sets are independent. Removing any other member of that circuit while inserting $i$ gives a basis. These fundamental circuit facts also follow by taking a minimal dependent subset and using circuit elimination at $i$ to rule out a second one.

There are at least $r-1-|J|$ choices of such a member in $B\setminus D$. Swap it with $i$ between the two sets. The new smaller set is independent by paving, and the resulting pair is positive with the same monomial. Each positive pair has at most $r-1-|J|$ reverse choices, since the incoming element must lie in its smaller set outside $J$. This number is positive whenever a negative pair exists. Counting exchanges proves coefficientwise nonnegativity. For a nonloop $i$, choose a basis $B$ containing it. The monomial of $(B,B\setminus\{i\})$ has coefficient one, since the smaller set consists of all doubled variables and the larger set adds $i$. This gives strictness. Apply Theorem 1. $\square$

The conclusion concerns a freely added element paired with an original one. Two arbitrary elements of a paving matroid can have positive correlation, as in [Jerrum's example reported by Huh, Schröter and Wang, Example 4, p. 3](https://arxiv.org/pdf/1806.02675). Their Theorem 6 on the same page addresses two free elements.

## One shared slot with arbitrary inspection prices

Partition the locations into nonempty groups $G_i$, with $k_i$ private miss slots in group $i$ and one slot shared by all groups. Assume $0\le k_i<|G_i|$. A miss can use a private slot in its group or the shared slot. Thus the allowed miss sets satisfy

$$
\sum_i (|D\cap G_i|-k_i)_+\le 1,\qquad (z)_+=\max(z,0).
$$

These are the independent sets of a transversal matroid of rank $r=1+\sum_i k_i$. Each basis has exactly one group with $k_i+1$ misses and every other group at its private capacity. Prices may vary even within a group. Define

$$
E_{i,j}=\sum_{\substack{U\subseteq G_i\\ |U|=j}} x(U),\qquad
\ell_i=\frac{E_{i,k_i-1}}{E_{i,k_i}},\qquad
a_i=\frac{E_{i,k_i+1}}{E_{i,k_i}},\qquad L=\sum_i\ell_i ,
$$

where $E_{i,-1}=0$ and $E_{i,0}=1$.

**Theorem 3.** The exact guaranteed saving and the all-bases bound are

$$
S=L+\delta,\qquad \sum_i a_i(\delta+\ell_i)_+=1,\qquad
H=L+\frac{1-\sum_i a_i\ell_i}{\sum_i a_i}.
$$

The scalar equation has a unique real solution since its left side increases continuously and strictly from zero to infinity after the first positive part becomes active. Sorting the breakpoints $-\ell_i$ and scanning the linear pieces suffices to find it. Equality $S=H$ holds exactly when every $\delta+\ell_i\ge0$. The optimal policy chooses which group to visit last, then uses a fixed hit quota on entry to each group.

**Proof.** For a nonempty set $T$ of group indices, restrict the adversary to bases whose extra miss is in a group in $T$. After dividing by $\prod_i E_{i,k_i}$, their total weight is $\sum_{i\in T}a_i$. Every configuration at the private capacities extends to such a basis because $k_i<|G_i|$ for each $i\in T$. These configurations contribute total weight one to the shadow after deduplication. Dropping a miss elsewhere leaves a group $i\in T$ with one extra and a group $j\ne i$ with one fewer. All such configurations occur, with weight $a_i\ell_j$ for each pair of indices. Hence

$$
S\le L+\frac{1-\sum_{i\in T}a_i\ell_i}{\sum_{i\in T}a_i}.
$$

All groups give $H$. Taking $T=\{i:\delta+\ell_i>0\}$ gives $S\le L+\delta$. The all-groups expression exceeds $L+\delta$ precisely when omitting the positive-part operation would include a strictly negative summand.

Choose the last group $J$ with probabilities $\pi_i=a_i(\delta+\ell_i)_+$. Visit the others in any fixed order. Put $h_i=|G_i|-k_i$. In each group seek $h_i$ hits or exhaust it, always stopping at the global target $K=\sum_i h_i-1$. In the last group the required number is $h_J$ if an earlier group fell short, and $h_J-1$ otherwise.

For a required count $h$ use [Lidbetter's known-count strategy, Section 6, pp. 14–15](https://arxiv.org/abs/2502.10551) independently within the group. Choose the first $h$ locations with probability proportional to the product of their prices, then shuffle the rest uniformly. With exactly $h$ hits the expected saving is the ratio of the elementary symmetric sums of prices of degrees $h+1$ and $h$. By complementation this is $\ell_i$ at $h=h_i$ and $1/a_i$ at $h=h_i-1$. Zero required hits save the whole group. Additional hits can only shorten the required prefix in a fixed order.

If group $i$ has the extra miss, it saves zero unless last. When last it saves $1/a_i$ in expectation. Each other group saves at least $\ell_j$. Thus the expected saving is at least

$$
L-\ell_i+\pi_i/a_i=L-\ell_i+(\delta+\ell_i)_+\ge L+\delta .
$$

If no group exceeds capacity, conditional on $J=j$ the saving is at least $L-\ell_j+1/a_j$. Since $\pi_j\le1$, the preceding bound applies here too. This covers all surplus placements. $\square$

## The correlation obstruction at two prices

Take $m\ge1$ groups of $b\ge2$ unit-price locations with one private slot each. Add a singleton group containing $e$ of price $t>0$ and no private slot. Then $K=m(b-1)$.

The free extension is the known construction $N_b^{m+1}$ in [Huh, Schröter and Wang, Definition 20 and the subsequent count, pp. 13–14](https://arxiv.org/pdf/1806.02675). Their $i$ is $e$ and their $j$ is a new location $f$ eligible for every slot. Any independent set one short of a basis leaves a slot available for $f$. Their construction supplies the correlation obstruction. The following search value is a specialization of Theorem 3.

**Corollary.** Put $a=m(b-1)/2$, $L=m/b$ and $R=(m-1)/b+1/a$. Then

$$
H=\frac{L+atR}{1+at},\qquad S=\min(H,R).
$$

Indeed $(\ell_i,a_i)=(1/b,(b-1)/2)$ for each ordinary group and $(0,1/t)$ for the singleton. The equation becomes $a(\delta+1/b)_++(\delta)_+/t=1$. If $a\le b$, the solution is nonnegative and $S=H$. Otherwise $\delta=1/a-1/b<0$ and $S=R$. Equality fails precisely when $m(b-1)>2b$, with shortfall $(L-R)/(1+at)$.

For five pairs at unit prices, the two layer counts are $112$ and $272$. The inclusion probability of $e$ falls from $5/17$ to $2/7$ as the size increases. The all-bases prior predicts a lower bound on the bill of $11-17/7=60/7$. The exact bill is $11-12/5=43/5$. The [rational checks](test_matroid.py) independently enumerate layer counts, shadow bounds and search policies. These are inspection guarantees. Computing the policy on arbitrary matroids can itself require substantial counting work.
