# Optimal row reuse across checkpoints

At integer updates $t=0,\ldots,H$ with $H\ge3$, choose a set $S_t$ of $m_t$ distinct rows from a panel of $N\ge2$. A skipped update has $m_t=0$. Each row costs $F$ on its first inspection and $c(g)$ on each return, where $g$ counts updates since its last inspection. Write $C(S)$ for total cost. Fix any order of the panel and let $P_t$ contain its first $m_t$ rows.

**Theorem.** The common order minimizes cost for every demand vector if and only if $F\ge\max_{1\le g\le H}c(g)$ and $c$ is nondecreasing and discretely concave on the positive gaps. Equivalently, writing $d_g=c(g)-c(g-1)$ for $2\le g\le H$, the conditions are
$$
F\ge c(H),\qquad d_2\ge d_3\ge\cdots\ge d_H\ge0.
$$
These conditions allow dense recomputation at price $F$ and incremental refresh at a constant price per update, taking the cheaper option on each return.

## Exact excess cost

Extend $S_t$ and $m_t$ outside the horizon by the empty set and zero. Let $U$ count distinct rows ever seen and $M=\max_t m_t$. Let $W_{k,u}$ contain every row inspected at least once in the window $u-k<t\le u$. Define
$$
D_{k,u}=|W_{k,u}|-\max_{u-k<t\le u}m_t.
$$
Set $d_{H+1}=0$, $w_k=d_k-d_{k+1}$ for $2\le k\le H$, and $b=c(1)-d_2$. For arbitrary prices,
$$
C(S)-C(P)=(F-c(H))(U-M)
+\sum_{k=2}^H w_k\sum_{u=0}^{H+k-1} D_{k,u}.
$$

**Proof.** Telescoping gives $c(g)=b+\sum_{k=2}^H w_k\min(g,k)$ by matching the value at one and all successive differences. Charge the same formula at $g=H$ for a first visit, adding $F-c(H)$ once per visited row. The unrestricted term $b\sum_t m_t$ is common to all assignments.

For one row, put the integer interval $[t,t+k)$ at each visit $t$. The first interval contributes $k$ points. Each subsequent interval adds $\min(g,k)$ points because the immediately preceding interval ends furthest to the right among earlier intervals. Summing union sizes over rows and counting instead by point $u$ gives the sum of window union sizes, including the tail through $H+k-1$. For $P$ each window union has size equal to its largest demand, and the global union has size $M$. Subtraction proves the identity.

Every excess $D_{k,u}$ and $U-M$ is nonnegative. Under the stated conditions all weights are nonnegative, proving optimality. Equality requires precisely that each term with positive weight vanish. In particular one may change the common order after any full-panel inspection without increasing cost. Every window spanning the change contains the full panel, and the global union is already full. This conclusion charges neither sorting nor data movement.

## Necessity

Use rows $A,B$ in that order and set all unlisted demands to zero. At $0,g$ request one row each. Replacing the second $A$ by $B$ costs an extra $F-c(g)$, which must be nonnegative for every gap.

For $1\le x<y\le H$, request both rows at zero and one each at $y-x,y$. Switching only the last inspection to $B$ replaces $c(x)$ by $c(y)$, proving monotonicity.

For $2\le g\le H-1$, request both rows at $0,g+1$ and one each at $1,g$. The prefix visits $A$ twice in the middle. Switching the visit at $g$ to $B$ changes the two rows' combined return cost from $2c(1)+c(g-1)+c(g+1)$ to $2c(1)+2c(g)$. Optimality forces $d_g\ge d_{g+1}$. $\square$

## When inspection counts follow from search

**Corollary.** Conditional on the entire sequence of error counts, suppose each update's error set is a uniform subset of the prescribed size, independently across updates. Use a common checkpoint schedule, stop on the first pass, and put zero demand thereafter. Reject on reaching a fixed error quota, rounding the last inspection up to the same tile boundary for every policy, capped at $N$. On a pass inspect the full panel. Under the theorem's price conditions a fixed order minimizes expected cost among nonanticipating searches that inspect each row at most once per update and see only the inspected error bits and independent randomization.

Indeed, conditional on the counts, past updates and the first $j<N$ inspections at this update, if $a$ errors have appeared out of $e$ in the panel, the next unseen row has error probability $(e-a)/(N-j)$ regardless of its identity. Thus one may feed all policies the same random sequence of bits drawn without replacement at each update, assigning successive bits to their chosen rows. Each policy has the correct marginal law. Tile rounding, full checks and stopping give identical demands in this coupling. Apply the theorem on every realization and average.

A fixed adversarial placement can change the length of a search when the order changes. Likewise, persistent errors or informative margins can make row identities predictive. The corollary gives no minimax guarantee and makes no claim of optimality for dynamic validation or elapsed training time.

## Relation to prior work

Common-prefix optimality is a specialization of [unit commitment with concave start-up costs](https://arxiv.org/abs/1503.01281) and [submodular rearrangement](https://arxiv.org/abs/1902.05520). We use the explicit excess formula to price forced rebuilds and unused products in validation. The [literature notes](LOCAL_PRIOR.md) discuss the overlap and the limitations of a priority claim.
