# How far may a validation snapshot be postponed?

A multiclass classifier updates a known set of classes at each step. A validation example that is wrong now may have several rival classes above its true class. Even after the winning class changes, a second rival can continue to certify a mistake. This lets a validator postpone scoring without assuming that accuracy increases.

## Information and loss

There are $N$ examples, $C\ge2$ classes, a target $1\le T\le N$ and checkpoints $0,\ldots,H$. The score table at the anchor 0 is known. First consider a failing anchor. At step $v$ a known set $D_v$ of columns is replaced. Updated entries can be arbitrary finite real numbers, independently across entries in the logical sense that every assignment is permitted. No probability model is needed. Other entries persist. Lower class ID wins a tie.

A snapshot at $s$ after one at $t$ reveals the entire current table. It needs only the latest version of each column in

$$
B(t,s)=D_{t+1}\cup\cdots\cup D_s .
$$

A rule must stop at the **first** checkpoint with at least $T$ correct examples, or certify failure through the horizon. Before advancing past a checkpoint it must establish the rejection. It cannot go back, inspect partial columns, obtain intermediate scores from training or rely on an unobserved success being impossible under particular model dynamics. Snapshots are the only source of new scores. A success requires a snapshot, even when a scoring implementation works ahead. A late-start experiment can take its first monitored table as the common anchor, stopping immediately if it passes. Its guarantee then concerns only that suffix. For a baseline given the table at 0 but monitoring from 1, a failing initial table is required for the first skip. If the initial table already meets the target, inspect 1 directly.

## Exact certificate and a generalization

Write $b_j(t)$ for the next step after $t$ when class $j$ is updated, or $H+1$ if there is none. In row $i$ let $y_i$ be the true label and $R_i(t)$ the set of rivals ranked ahead of it. Define the first possible time of correctness for the row, including the current time, by

$$
e_i(t)=
\begin{cases}
t & |R_i(t)|=0,\\
\min\left(b_{y_i}(t),\,\max_{j\in R_i(t)} b_j(t)\right) & \text{otherwise}.
\end{cases}
$$

Let $q(t)$ be the $T$th smallest of these times. At a failing snapshot $q(t)>t$. The implementation may assign zero to the already correct rows because these all precede the desired order statistic.

**Theorem 1.** For $t\le s\le H$ the maximum possible number of correct rows at $s$, given the information at $t$, is exactly

$$
U_t(s)=\sum_{i=1}^N \mathbf{1}\{e_i(t)\le s\}.
$$

Consequently $q(t)$ is the earliest possible pass, with $H+1$ meaning no pass is possible. Every legal next snapshot time is at most $q(t)$ unless the rule can already certify the whole remaining horizon.

**Proof.** Before a wrong row's expiry, the true score and at least one outranking rival persist, so it must still be wrong. For the matching construction, choose a number larger than the absolute value of every current score. At every update write that number in each touched true entry and its negative in each touched rival entry. This realizes the upper envelope for all rows and all future times simultaneously. In particular when $q(t)\le H$, advancing beyond $q(t)$ could miss the first pass in a legal continuation consistent with all past observations. $\square$

The envelope need not be sharp for a constrained model. If updated entries are independently restricted to known closed intervals, assign the truth the upper endpoint of its current replacement interval and each rival its lower endpoint. This again realizes the maximal count simultaneously. With varying bounds that count can decrease, so use its first crossing in place of the order statistic. Monotone reach below still follows if each future replacement range depends only on the known update calendar.

This argument also gives the top-$k$ version for $1\le k<C$. Use $e_i(t)=t$ when fewer than $k$ rivals outrank the truth. Otherwise replace the maximum by the $k$th **largest** next update among the outranking rivals. At the indicated time fewer than $k$ old outrankers remain unless the truth itself has already been updated. Simultaneous updates and ties are included. The same construction works for any coordinatewise increasing acceptance predicate on these success bits, by testing the predicate on the attainable envelope.

Tracking just the current winning rival gives a safe lower estimate of the expiry, potentially far too early. For a single row with two outrankers, updating either one alone is insufficient when the true class stays fixed. Updating both can suffice. More generally the gain from making a set of columns available need not be submodular. It need not be supermodular either, since with just one rival either the truth update or the rival update can suffice on its own.

**Separation from a fixed number of witnesses.** Consider a rule that retains only the $b$ highest-scoring outrankers in a row, then schedules its next check by the same expiry formula on the retained witnesses. For fixed $b\ge1$, this rule can pay arbitrarily many times as much as the complete envelope. Give one wrong row $b+1$ outrankers, with all the first $b$ strictly above the last. The first $b$ columns are updated cyclically for $r$ rounds and retain exactly their original scores. Only then is the truth updated to win. All other rows, if present, stay correct and the target is all rows. The retained witnesses force a check after each round and another at the end. The omitted outranker certifies the error until the final update. At unit column prices the respective bills are $rb+1$ and $b+1$. This includes Winner at $b=1$. It is a separation for the specified choice of witnesses. A single outranker chosen for the latest next update already suffices once the whole table and calendar have been examined.

## How much does the first unresolved check cost?

The same envelope determines the information needed for a single threshold decision. Here permit row probes at the candidate checkpoint instead of requiring a full snapshot. Each probe reveals one current correctness bit at a positive price. There are no other observations after the anchor. We require the exact pass or fail decision, without returning the complete accuracy. This is a different objective from minimizing the cost of a schedule of full snapshots.

**Corollary (first unresolved decision).** Consider any step $s$ after the failing anchor at which at least one column has been replaced. Let $U=U_t(s)$ be the number of potentially correct rows. If $U<T$ no payment is needed. Otherwise restrict prices to the $U$ potentially correct rows. Put $k=U-T+1$, $m=\max(T,k)$ and write $e_j$ here for the degree-$j$ elementary symmetric sum of their prices, including $e_{U+1}=0$. The least worst-case expected bill of an exact randomized rule is

$$
\sum_i c_i-\frac{e_{m+1}}{e_m}.
$$

**Proof.** The remaining $N-U$ rows are certainly wrong. Every binary pattern on the $U$ rows is feasible. For desired hits use the maximizing assignment from Theorem 1. For any desired miss, set a touched truth sufficiently low if it changed. If only rivals changed, set a touched rival sufficiently high. The choices are independent across rows. At the first potentially passing time every earlier step fails in each construction.

Passing requires observing $T$ correct bits and failing requires $k$ incorrect bits. Until either count is reached both completions remain possible. Against inputs with exactly $m$ bits of the outcome that has the larger requirement, all those $m$ locations must be found. This gives the displayed lower bound by [Lidbetter's search game](https://epubs.siam.org/doi/10.1137/120893938).

For the matching upper bound use the known-$m$ static randomized order, stopping at either threshold. If the winning requirement is $h\le m$, take any $h$ locations that witness this outcome, extending them to an arbitrary fixed set of size $m$ independently of the order. For every permutation the decision occurs no later than the last member of this extension. The fixed-order equalizer has the stated expectation for every such extension. This proves optimality without knowing which outcome occurs. $\square$

For unit prices the bill is $m(U+1)/(m+1)$. At the first unresolved checkpoint write $U=T+b$, where $b$ counts the extra rows that became eligible at or before this crossing of the envelope. If $b=0$ every potentially correct bit may be needed, giving worst-case cost $T$. Even if the objective counts only bills on failures, an exact rule must pay at least $(b+1)(U+1)/(b+2)$ in worst-case expectation. Restricting to inputs with exactly $b+1$ incorrect bits among the $U$ rows gives this value, and a uniform shuffle attains it. Thus the failure bill can jump from zero to at least $(T+1)/2$ in one update. Requiring the exact full count on a pass makes the worst-case bill the total price of the $U$ rows, since an all-correct assignment among them forces every probe.

This reduction uses the existing known-count search value. Its role is to translate the information left by a snapshot into a price for resolving a possible pass. The [finite checks](test_decision.py) enumerate assignments and test the fixed mixture against the two-sided decision problem. The timing code purchases score columns, not individual row decisions.

## Pathwise optimal number of snapshots

For a fixed realized trajectory, put $q(t)=t$ on the first passing table. Use $H+1$ as a free terminal marker if there is no pass. The greedy rule takes the snapshot at $q(t)$, unless this is the terminal marker. In that case it certifies the rest of the path without scoring.

**Theorem 2.** Greedy uses the fewest snapshots on every path among universally correct causal full-snapshot rules. The comparator may even use hindsight to choose its cuts, provided each skipped checkpoint is certified from the preceding table. This applies to the untruncated greedy rule.

**Proof.** On the trajectory up to and including the first pass, $q(t)$ is nondecreasing. Indeed the continuations compatible with a later snapshot at $s$ form a subset of the possibilities at $t<s$, when evaluated at any common time $u\ge s$. The actual path from $t$ through $s$ can be prepended to any continuation at $s$. Thus $U_s(u)\le U_t(u)$, giving the claim even if some previously wrong rows have become correct.

Let greedy and another schedule reach $g_i$ and $a_i$ after $i$ moves from a common anchor. Include a terminal move on failure for both schedules, and extend a finished schedule by keeping its endpoint fixed. Theorem 1 gives

$$
a_{i+1}\le q(a_i)\le q(g_i)=g_{i+1}
$$

whenever $a_i\le g_i$, taking $q(H+1)=H+1$. Induction shows greedy finishes first or ties. Subtracting the common terminal move in the failure case proves the statement. $\square$

**A checkable lower certificate.** Form the integer intervals $(t,q(t)]$ for each failed checkpoint before the first pass with $q(t)\le H$, including the anchor when applicable. On a no-pass path include all failed checkpoints subject to that same restriction. Any admissible sequence must hit each interval. Otherwise its last snapshot at or before $t$ (possibly the anchor) would have a deadline at most $q(t)$ and no following purchase by then. Conversely hitting every interval suffices because this requirement applies in particular at every selected failing snapshot. Intervals starting at the successive greedy snapshots, including the anchor, are disjoint up to the final finite deadline. Their number matches the greedy purchase count and certifies optimality. This is the standard interval stabbing argument once monotone reach has been established.

## Price of using the fewest snapshots

Let $p(S)$ be the nonnegative cost of scoring a set $S$ of distinct columns in one acquisition. Assume monotonicity under inclusion and subadditivity under union. The price must be the same function throughout the path. It may include a fixed setup charge. Charge $p(B(t,s))$ for an actual snapshot. Other costs, including scanning a table to compute $q$, are outside this comparison unless identical for both schedules.

**Theorem 3.** For a path ending in success, or a rule requiring a final snapshot even on failure, the post-anchor bill of greedy is at most twice that of any admissible schedule. The constant two is sharp for greedy even with unit column prices. On an optional-terminal failure the same factor holds for the **total** bill including a common initial price at least $p(\{1,\ldots,C\})$. Without that initial charge the post-anchor ratio on failures is unbounded.

**Proof.** First take a common final paid endpoint. If a comparator segment $(a,b]$ starts at $g_i\le a<g_{i+1}$, then $b\le q(a)\le q(g_{i+1})$, so it intersects at most two greedy segments. For forced terminal snapshots truncate each jump at $H$. Split the greedy segments at the comparator cuts. By subadditivity their original total cost is at most the sum of the fragment costs. By monotonicity each comparator segment pays enough to cover each of its at most two fragments separately. This proves the factor two.

On optional-terminal failure the comparator may stop purchasing earlier. If its last snapshot at $a$ already certifies the rest, $q(a)=H+1$. The next greedy snapshot at or beyond $a$, if any, also certifies the rest. Thus at most one greedy segment extends beyond the comparator's final paid cut. Discard this segment before the intersection argument. Its cost is at most the price of the entire catalog. This gives

$$
G\le 2P+p(\{1,\ldots,C\}),
$$

where $G,P$ are post-anchor bills. Adding a common initial charge at least the last term gives the claimed total-cost comparison. If greedy stops earlier, the same intersection argument simply ignores the comparator suffix. $\square$

**A sharper diagnostic.** For a shared paid endpoint and $p(S)=\beta+\sum_{j\in S}w_j$ with $\beta,w_j\ge0$, let $m_G,m_P$ count the respective snapshots. For each comparator segment cut in two by greedy, let $L,R$ be the sets of columns updated on each side of the cut. Then

$$
G-P\le -\beta(m_P-m_G)+\sum_{\text{split segments}}\sum_{j\in L\cap R}w_j .
$$

Apply the fragment argument to the additive column component alone. Only a column bought twice contributes an extra charge. Add the actual difference in setup costs. Thus greedy is optimal for these prices if no column repeats within any comparator segment. For a given trajectory an exact hindsight comparator is also available. From each failing $t$ allow arcs to all $t<s\le\min(H,q(t))$ at price $p(B(t,s))$. End at the first pass, or add free terminal arcs from states with $q(t)=H+1$ when terminal scoring is optional. The shortest path gives the optimum by Theorems 1 and 2 and the feasibility of every earlier cut. The optimum requires future tables, even though the greedy rule does not.


## Extremal paths and a lower bound for any causal rule

Use classes $A,B_1,\ldots,B_m$ and a static champion $Z$. Give each class a row in which it is the truth. In each nonchampion row set the champion score to one, the truth score initially to zero, and every other score to minus one. In the champion row its score stays strictly highest. Only the truth entries of updated classes need vary. All rows must be correct. At a snapshot where all nonchampion rows fail, $q$ is the first time by which all nonchampion classes have been updated again.

**Sharpness.** Write $B$ for the sequence $B_1,\ldots,B_m$. Repeat the cycle $A,B,B,A$ a total of $r$ times. A replaced column may receive its old value. Leave all rows unchanged except in the final cycle, where the second occurrence of each class sets its own truth score to two. The first pass is the very last step. Greedy buys after the first $B$ sequence and at the end of each cycle. At unit column prices it pays $2r(m+1)$. A feasible comparator buys immediately after the opening $A$ and at the end of each cycle. The opening $A$ still fails and cannot be corrected until the closing $A$. This costs $r(m+2)$. The ratio tends to two as $m$ grows. Even adding a common initial $m+2$ to each bill leaves the same supremum as $r$ and $m$ grow. Leaving every row unchanged through the last cycle gives the same example for failure, with or without a forced terminal snapshot.

**Why the failure qualification matters.** Use just the sequence $A,B$ and leave the rows unchanged. Greedy buys all $m+1$ changed columns at the end. A single early snapshot of the update to $A$ establishes permanent failure because $A$ cannot change again. It costs one. This example excludes a uniform factor for post-anchor charges on optional-terminal failures.

**Theorem 4.** Even on successful paths, no deterministic universally correct causal rule can guarantee a post-anchor multiplicative factor below $\sqrt{2}$ against the hindsight optimum over all positive setup charges and unit column prices. The corresponding lower bound for zero-error randomized rules against a trajectory fixed before their private coins is $(1+\sqrt{2})/2$ in expectation.

**Proof.** Take a single cycle and a setup charge $\beta=m/\sqrt{2}$ per snapshot. Compare two trajectories with the same anchor and update schedule. The late trajectory is the success example above. In the early trajectory the first replacement of every class sets its own truth score to two. This trajectory passes immediately after the first $B$ sequence. Let $u=m+1$ be that time. Both trajectories are indistinguishable before the first purchase. The first purchase must be no later than $u$.

If the rule buys before $u$, it needs another purchase at $u$ on the early trajectory. It pays at least $2\beta+m+1$, whereas waiting until $u$ costs $\beta+m+1$. If the rule waits until $u$, on the late trajectory it must buy all $m+1$ columns both up to $u$ and again afterwards. It pays at least $2\beta+2m+2$ against a feasible bill of $2\beta+m+2$. The respective lower bounds on excess ratios are

$$
\frac{\beta}{\beta+m+1},\qquad
\frac{m}{2\beta+m+2}.
$$

Both tend to $\sqrt{2}-1$. A deterministic rule must incur one of these losses. For a randomized rule at least one choice has probability at least one half. Fix the corresponding trajectory before drawing its coins. Every other outcome has cost at least the optimum, proving the second bound. $\square$

## A stronger obstruction with no setup charge

**Theorem 5.** On successful paths with one column updated per step and unit column prices $p(S)=|S|$, the worst-case ratio of post-anchor cost to the hindsight optimum is at least $(1+\sqrt 5)/2$ for every universally correct deterministic causal rule. For a zero-error randomized rule the corresponding lower bound on the worst-case expected ratio is $4/3$, with the trajectory fixed before its private coins.

**Calendar.** Fix $n\ge2$. Use $n$ rows with true classes $A_1,\ldots,A_n$ and the static champion $Z$ above. Initially all $n$ rows fail and the target is $n$. Add $n^2$ dummy classes without rows of their own. Each dummy score is minus one and every dummy replacement writes minus one again. The calendar has two parts.

* First, for $i=1,\ldots,n$ in order, update the first $n\min(i+1,n)$ dummy columns once each, then update $A_i$.
* Next, update all $n^2$ dummy columns once each, then update $A_1,\ldots,A_n$ in order.

Every listed update occupies its own step. On trajectory $k$, the first update of $A_k$ leaves its truth score at zero. Every other truth update sets its score to two. The first pass is at the second update of $A_k$. The comparator can buy at the two updates of $A_k$. The anchor excludes success before the first update of $A_n$, and the observed error at the first update of $A_k$ persists until its second update. Normalize all bills by $n^2$. The first purchase costs at most $[n(k+1)+k]/n^2$, and the second at most $(n^2+n)/n^2$. Thus the optimum on trajectory $k$ satisfies

$$
\mathrm{OPT}_k\le 1+k/n+3/n.
$$

**Extracting bids from a rule.** Fix the coins and follow the reference trajectory where every first truth update succeeds. Its first pass requires a purchase at the first update of $A_n$. Start with $x_0=0$. At each reference snapshot let $j$ count the first truth updates already made. Select the first snapshot with $j>nx_0$ and put $x_1=\min(j+1,n)/n$. After selecting bid $x_i$, select the next snapshot with $j>nx_i$ and use the same formula for $x_{i+1}$. End when a bid reaches one. This gives a strictly increasing sequence ending at one. The extra index in the rounding allows the rule to purchase anywhere inside a dummy block.

Each bid costs at least its value in aggregate from the preceding selected snapshot or anchor. The first selected snapshot includes the full dummy block preceding its $A_j$ in that interval. Later selected indices $j$ increase by at least two, so the same is true even if the preceding selected snapshot was partway through the next dummy block. Additional purchases within each interval together cost at least its distinct column count.

On trajectory $k$ the rule makes the same purchases up to and including the first selected snapshot with $nx_i\ge k$. Indeed every reference snapshot strictly before this one has $j\le nx_{i-1}<k$, so its scores are indistinguishable from those on trajectory $k$. The next purchase is committed before observing its scores. The entire second-part dummy block remains after the selected snapshot and must be paid for by the first pass. Consequently the normalized bill $C_k$ satisfies

$$
C_k\ge 1+\sum_{i:\,nx_{i-1}<k} x_i .
$$

**Deterministic bound.** Suppose a rule guarantees ratio $1\le\rho<2$. A single bid gives $2\le\rho(1+4/n)$ at $k=1$. Otherwise let $x$ be the penultimate bid and $y$ its predecessor, allowing $y=0$. Use $k=ny+1$ and $k=nx+1$ respectively. Keeping only the last few mandatory charges gives

$$
1+y+x\le\rho(1+y+4/n),\qquad
2+y+x\le\rho(1+x+4/n).
$$

Substitute the first upper bound on $x$ into $1\le(\rho-1)(1+x)-y+4\rho/n$ from the second. This yields

$$
1\le \rho(\rho-1)+[(\rho-1)^2-1]y+4\rho^2/n
\le \rho(\rho-1)+4\rho^2/n.
$$

The last inequality for the ratio also follows in the single-bid case. Sending $n$ to infinity proves the deterministic bound.

**Randomized bound.** Choose $k$ uniformly from $1,\ldots,n$ independently of the coins. The reference sequence and all $n$ alternatives are finite in number, so a zero-error rule is correct on all of them simultaneously with probability one. For each such coin realization,

$$
\frac1n\sum_{k=1}^n C_k
\ge 1+\sum_i x_i(1-x_{i-1})
\ge 1+\sum_i(x_i-x_{i-1})=2.
$$

Average over the coins. The mean of $\mathrm{OPT}_k$ is at most $3/2+7/(2n)$, so some fixed $k$ has expected ratio at least $4n/(3n+7)$. Taking the limit proves the claim. $\square$

These lower bounds concern pure multiplicative guarantees with the initial table already supplied. They leave a gap to the upper bound for greedy. No optimal competitive ratio for all causal algorithms is asserted.

## What the implementation tests

The [native head](head.cpp) scores all changed class columns at each coalesced snapshot. Its Envelope branch uses the exact top-one expiry above until a short predicted jump triggers switching to blocks. Winner uses only one rival. The fallback evaluates consecutive updates in a batched matrix product and can do work past the first passing step. The minimum snapshot theorem is for pure Envelope, equivalent to an always-active cutoff of one. The distinction can be arbitrarily large. Prepend one truth update that leaves the wrong row unchanged in the separation example. The first jump is then one. Any cutoff above one retires the calendar permanently, even though a fresh calculation at step one would allow skipping to the final truth change. It does not assert an optimum for a hybrid cutoff or for the timing results.

For a prototype learner, future column values across examples are coupled by their common feature vectors. The retained outranker argument is still a sufficient certificate. The completion attaining it, the lower bounds on possible schedules and the extremal examples use the larger arbitrary-replacement model. A policy using geometry, partial probes or retrospective reconstruction can escape those restrictions. Neither counting snapshots nor pricing column sets alone captures memory traffic, certificate construction, synchronization or elapsed training time.

## Related methods and scope of originality

[Basch et al.](https://graphics.stanford.edu/~comba/papers/socg.pdf) maintain geometric certificates and process their expiration events. [Mouratidis, Bakiras and Papadias, Section 5](https://cse.hkust.edu.hk/~dimitris/PAPERS/SIGMOD06-Topk.pdf) use score and expiration dominance in sliding-window top-$k$ monitoring. [Garofalakis and Samoladas](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ICDT.2017.14) derive local conditions sufficient for global predicates. [McMahan](https://arxiv.org/abs/2108.04422) studies online aggregation with deadlines on rooted trees. These are important precedents for expiration, safe monitoring and combining purchases.

Here the observable object is a full score snapshot, updates have a known support and unrestricted unseen values, and the goal is to detect the first time a count of correct labels reaches a threshold. The proposed results combine a simultaneous row envelope with a pathwise comparison against every admissible partition, including the distinction between terminal charging conventions. The monotone reach and intersection arguments themselves are elementary. A targeted literature search found no exact match for the combined statements. It cannot establish priority.

The [synthetic checks](test_expiry.py) enumerate legal score completions, certificate schedules and charged paths, including ties and the optional-terminal counterexample.
