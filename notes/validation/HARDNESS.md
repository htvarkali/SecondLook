# Verifying a supplied set of misses is coNP-complete

**Decision problem.** Given an explicit grid from 0 to $H$, the first hit of each path and a set of disclosed post-hit misses, let $B$ check both endpoints and every distinct first hit. Is $B$ a minimizer of total work per detection among all fixed schedules containing both endpoints, for **every** compatible binary continuation? Checks leave the trajectory unchanged. Each path stops at its first observed hit or at $H$. At least one path has a first hit. Grid times are binary-encoded nonnegative integers. Prices are positive rationals with a finite binary encoding. A schedule with no detections cannot win.

**Theorem.** The decision problem is strongly coNP-complete even for consecutive integer times, unit update and check prices, and a first hit on every path. The same result holds for total work alone. The proof concerns verification of a supplied disclosure set. It does not establish the complexity of finding a smallest one.

## A rival schedule is a short witness

The completion in which every undisclosed post-hit cell is positive simultaneously minimizes each rival's work and maximizes its detections. The reference $B$ always stops at the recorded first hits. Thus a strict improvement on some completion exists exactly when one exists on this optimistic completion. A proposed rival can be scored in polynomial time by scanning the explicit input and comparing the two ratios by cross multiplication. This puts the complement in NP. See also the [separation routine](certify.py).

## Reduction from Set Cover

Take a universe of $n\ge 1$ elements, $m$ sets $S_1,\ldots,S_m$ and a budget $1\le k\le m$. Deciding if at most $k$ sets cover the universe is NP-complete. [Karp’s 1972 paper](https://link.springer.com/chapter/10.1007/978-1-4684-2001-2_9) takes the universe to be the union of the sets in its [Main Theorem, item 6, p. 94](https://sites.cc.gatech.edu/classes/AY2010/cs6505_spring/lectures/karp.pdf#page=10). That subclass suffices. Empty universes and budgets above $m$ in that subclass can be answered directly.

Write
$$
N=n(k+1),\qquad C=N(k+3),\qquad
M=N(C+m+k+1),\qquad H=C+M(k+1)+1.
$$

Use the full unit grid $0,1,\ldots,H$. The early times are $1,\ldots,k+1$, and set $S_j$ has a late time $C+j$. All late times lie strictly between the early times and $H$.

- For each element $e$ and each early time $i$, create one path with first hit $i$. Leave its post-hit result undisclosed at $H$ and at the late times for sets containing $e$. Disclose every other post-hit result as a miss, including every later early time.
- Add $M$ paths whose first hit is $H$.

All numbers and the explicit grid, path list and disclosure list have polynomial size in the Set Cover input. In particular $k\le m$ and the construction takes at most $O((M+N)(H+1))$ entries.

On the optimistic completion, every schedule detects all $N+M$ paths by $H$, so ranking by total work and by work per detection agrees. On the first $N$ paths, $B$ spends exactly
$$
n\sum_{i=1}^{k+1}(2i+1)=C,
$$
since a hit at $i$ costs $i$ updates and $i+1$ checks. A schedule with $r$ interior checks spends $M(H+r+2)$ on the terminal paths. Its saving on these paths relative to $B$ is $M(k+1-r)$.

**A cover gives a strict improvement.** Check only the endpoints and the late times of a cover of size at most $k$. Every early path detects by $C+m$ after at most $k+1$ checks. Their total work is at most $N(C+m+k+1)=M$. The terminal paths save at least $M$, so the rival wins by at least $C>0$.

**A strict improvement gives a cover.** No winning schedule can run even one early path to $H$. Its updates alone would cost $H>C+M(k+1)$, exceeding the reference work on the early paths plus the largest possible saving on the terminal paths.

If $r\ge k+1$, there is no saving on the terminal paths. Keeping all early times cannot reduce early work, since the first hit remains fixed and no earlier reference check is removed. Omitting any early time forces a path from that group to wait until at least $C+1$, exceeding the entire reference work $C$ of the early paths. Therefore a winning schedule has $r\le k$.

At least one of the $k+1$ early times is then omitted. Its group contains one path per element, all of which must be detected before $H$. Only late times for sets containing the respective element can do this. The selected late times thus give a cover of size at most $k$.

This reduces Set Cover to the existence of a strictly better rival. Ties preserve universal optimality. The complement is NP-complete for either objective. All numerical quantities are polynomially bounded in the combinatorial input size, so the reduction survives unary encoding. [Claude’s internal audit](REVIEW.md) pointed out this strengthening.

## Finite checks and pruning

A time outside the early times, late times and endpoints is a miss on every path still running. Removing it saves checks on at least the $M$ terminal paths without changing any stopping time. Such times can be omitted from the search **while preserving the original time coordinates**. Renumbering the remaining points would change update costs.

[The tests](test_hardness.py) compare an independent Set Cover decision, direct schedule enumeration on the pruned grid and [exact separation](certify.py) on 271 small instances. Two further comparisons run separation on the full 54-point grid and its pruned version. They test both answers without enumerating the full grid's masks. From this directory run

```sh
python -B -m unittest -v test_hardness
```
