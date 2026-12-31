# How few user rankings would suffice with hindsight?

A user update can change the answer to a ranking query. Another update to the same user can erase the value of checking too early. We ask how many exact user checks would suffice if a planner knew the whole trajectory but still had to supply observable certificates at every required checkpoint.

## Information and charges

Take a fixed path of $n$ users and a hit target $1\le T\le n$. Keep the scheduled checks through the first passing check, inclusive, or the full schedule if none passes. For a delayed policy use only its monitored suffix. A **version** lasts from one local update until the next update to that user. Even if the answer happens to stay the same, a new version invalidates the old observation. A version covers the consecutive scheduled checks at which it is current. Discard versions covering no checks. Different users with identical intervals remain distinct.

The initial version of every user is known for free. Subsequent versions have an unknown binary answer until a refresh reveals it. The answer remains reusable until the version expires. Any unknown answers may occur independently in the sense of logical possibility. No probability model is assumed. A certificate of failure needs $n-T+1$ observed current misses. A certificate of success needs $T$ observed current hits. These counts suffice by counting and are necessary because all unobserved versions could have the opposite answer. The planner may use future answers and expiration times to choose which observations to buy. Foresight itself cannot serve as evidence.

## Reduction to interval multicover

For each sign $s$ (miss or hit), take just the checkpoints $j$ requiring that sign. Write $q_s$ for the required count and $f_{sj}$ for the number of still-current free versions of that sign at $j$. Let $I_v$ be the checks covered by paid version $v$ on this restricted timeline. Its sign is known to the planner. For each sign solve

$$
\begin{aligned}
\min_x &\sum_v c_v x_v,\\
\sum_{v:j\in I_v} x_v &\ge \max(0,q_s-f_{sj})\quad\text{for every }j,\\
x_v&\in\{0,1\}.
\end{aligned}
$$

Here $c_v\ge0$ is a fixed price per version. Unit prices count user refreshes.

**Proposition.** The sum of the two minima is exactly the minimum feasible certificate cost with foresight. It lower bounds the cost of every causal policy operating under the same rules on this path.

**Proof.** Charge once for each distinct paid version refreshed. The version can cover only checks within its own interval and only for its actual sign. Each check therefore satisfies the corresponding covering constraint. Conversely, for either sign refresh each selected version at its first covered check and retain the answer until invalidation. The chosen intervals supply the required observations at each point. Restricting to one sign's checks preserves consecutiveness, and no version can contribute to both signs. Thus the two optima can be realized together. A causal policy's purchases are among the feasible choices available with hindsight. $\square$

A delayed start does not reset the free versions. A user updated before monitoring starts can already be unknown at the first monitored checkpoint. The same distinction applies when updates between two checks skip several versions.

## Solving the offline problem

**Unit costs.** Sweep checks from left to right. Whenever the active selected intervals fall short of the residual demand, fill the deficit with unselected intervals covering that check, taking those ending latest first. Ties can be arbitrary.

To prove optimality, maintain an optimal cover containing every choice made so far. At a deficient check let $g$ be the next greedy choice. If the cover omits it, the cover must contain some other interval $b$ covering the current point outside the choices so far. Replace $b$ by $g$. All earlier requirements were already met by the fixed choices alone. From the current point onward $g$ covers every point covered by $b$ because it ends at least as late. The cover remains feasible at the same price. Inducting over choices proves the claim. The sweep takes logarithmic time per insertion or removal using a heap keyed by right endpoint and a counter of selected intervals expiring at each position.

**Fixed version prices.** Relax each variable to $0\le x_v\le1$. Each column of the covering matrix contains a single consecutive block of ones. For any square submatrix retain the temporal row order and subtract each preceding row from its successor, working from bottom to top. The determinant is unchanged. Every resulting column has at most one $+1$ and one $-1$. If all columns have both, the rows sum to zero. Otherwise a zero column gives zero determinant or expansion on a singleton column reduces the dimension. Induction gives determinants in $\{0,1,-1\}$. Signing rows and appending unit bound rows preserve this property by expansion. Every vertex therefore solves a nonsingular system with determinant of absolute value one and integer right side, so is integral. The bounded relaxation has an integral optimum.

These are standard covering tools. [Hochbaum and Levin, pp. 328–329](https://hochbaum.ieor.berkeley.edu/html/pub/cyclical-exactmatchingHL2006.pdf) describe bounded multicover, integer demands and the consecutive-ones case in shift scheduling. [Van Bevern et al., Section 2](https://hueffner.de/falk/c-interval-cover-ipl15.pdf) discuss the optimal greedy algorithm for uniform-demand single-interval cover. The exchange argument above allows varying demands. Our use is to count expiring user certificates on a fixed validation path.

## What foresight can buy

A special case connects the comparison to [paging with bypassing, Epstein, van Stee and Tamir, Section 4](https://math.haifa.ac.il/lea/pagesets_SWAT.pdf). Suppose all initial and subsequent answers happen to be misses, although the checker has no such promise. Check after each single-user update. A certificate permits at most $T-1$ dirty users. Treat dirty users as cached pages. An update to a clean user inserts a page. A refresh evicts a page and can immediately evict the newly updated one. The charge here occurs on eviction. Starting empty, insertions exceed evictions by the final dirty count.

**Corollary.** On these paths, refreshing the oldest pending user only when necessary costs at most $T$ times the offline minimum number of refreshes. No deterministic causal policy has a smaller worst-case factor, even allowing an additive constant.

**Proof.** If the oldest-first rule pays $C>0$ times, it makes $C+T-1$ insertions. Each block of $T$ consecutive insertions involves distinct users. Indeed, a user just inserted cannot be evicted until at least $T-1$ other insertions have occurred, and the insertion causing eviction is itself a different user's. At $T=1$ each block contains just one user. Every disjoint complete block requires at least one offline refresh during the block, since otherwise all $T$ users would be dirty at its end. There are $\lceil C/T\rceil$ such blocks.

Conversely, restrict updates to a fixed set of $T$ users. Before each update choose a currently verified user from this set. There is always one after certification. For any deterministic rule this construction defines a fixed path. In $L$ updates it forces at least $L-T+1$ refreshes. With hindsight, leave $T-1$ of these users pending whenever updated and refresh only the least frequently updated one, costing at most $L/T$. Letting $L$ grow proves sharpness. $\square$

This example concerns single-event checks and all-miss paths. It gives no competitive guarantee for mixed answers or arbitrary batches.

## Interpreting the benchmark

The skip rule in the [replay](ONLINE.md) needs no exception in the oracle. If $h$ hits are verified and $u$ users are pending, at least $n-h-u$ certified misses remain. After $a$ events at most $a$ of these certificates can expire. For $a\le T-1-h-u$ there are still at least $n-T+1$ of them at the skipped check. Those current intervals cover it in the formulation above.

Rechecking ten old outrankers and establishing a current miss counts as one refreshed user, just like a full scan. Dot products can have history-dependent costs because a past inspection can supply useful witnesses. The fixed-price relaxation does not model those dependencies, shared batch costs, cache locality, training or elapsed time. A separate inference rule that can certify a changed version without a user refresh, or a score bound coupling different users, changes the information model. A smaller number of refreshes alone need not yield a faster training loop.
