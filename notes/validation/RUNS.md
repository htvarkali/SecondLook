# A linear test for certifying a monitoring schedule with next-support disclosures

This is a mathematical supplement with synthetic checks and a separate fitting-set replay. It concerns a schedule shared by all starts. An optimality certificate certifies the cost of a fitted schedule on a fixed empirical sample. It cannot predict future performance or quantify the work needed to discover the right observations.

## Setup

A finite, possibly irregular grid contains zero and horizon H. Both are mandatory checks if still running. The first observed hit stops an attempt. Charge a per update and v per visited check, both positive. Divide total work over **all** attempts by detections. A zero denominator means infinite cost. At least one path hits under dense observation.

Each path supplies a dense first hit or a permanent failure. The support schedule B consists of the endpoints and all interior first-hit times. Its elapsed updates, visit count and detections are fixed across completions. Set q equal to its cost per detection. For a competitor with work C and S detections, use residual C − qS. A negative residual beats B. Assume passive checks and fixed external prices. Each disclosure fixes just one named post-hit binary cell, with no side information. Every unreported cell can vary independently.

It suffices to test one completion. Set all unspecified post-hit cells to success. This can only bring detections forward or change a miss into a detection. Thus every competitor has its smallest residual on this common completion. Only disclosed negatives matter.

## Singleton tests are necessary but insufficient

Use grid 0,1,2,3, first hits 1 and 2, a = 1 and v = 4. Disclose that the first path fails at 2. Both paths solve on the favorable completion for every schedule.

| Omitted times | Work |
|---|---:|
| None | 23 |
| 1 | 25 |
| 2 | 24 |
| 1 and 2 | 22 |

Deleting 2 after deleting 1 avoids a check at which the first path now fails. This interaction defeats even strict single-deletion tests on a fully supported, equally spaced grid.

## A linear certificate criterion

**Main result.** On any finite grid, suppose the disclosed misses of each group occur only at the next support time. There is an exact test of universal optimality using at most three critical competitors per interior support time. The same algorithm computes the minimum sufficient number of disclosures in this family or identifies impossibility. After ordering the grid and tallying the groups, it takes linear arithmetic work and space in the number of support times. Choosing the actual cells requires access to the available negatives. No bound on the cost of obtaining those outcomes is assumed.

First reduce the competing schedules to isolated runs of deletions. Then use the ordering of times to identify the most demanding tests in a single sweep.

### Step 1. Reduce to isolated runs

Write the support times as $s_0=0 < s_1 < \dots < s_m=H$. Let $n_i$ count paths first hitting at $s_i$, and $L_i$ count paths first hitting strictly later plus permanent failures. The only allowed disclosed negatives for group i are at $s_{i+1}$. Let $b_i$ be their number. This is the next **support** check, even if the full grid has intervening points. Group zero always stops immediately. For each gap with an interior grid point, write $z_i$ for its earliest such point between $s_i$ and $s_{i+1}$.

**Run criterion.** No spacing, deficit-size or multiplicity condition is required. The support schedule is universally optimal if and only if the following at most three competitors per interval have nonnegative residual. For every $1 \le l \le r < m$, omit exactly $s_l,\ldots,s_r$ from B. Define

$$
M=\sum_{i=l}^r n_i, \qquad
A=\sum_{i=l}^r [a(s_{r+1}-s_i)n_i-vL_i].
$$

The competitors and their residuals are

| Additional action | Residual |
|---|---|
| No added visit, if $r+1<m$ | $A + b_r[v+a(s_{r+2}-s_{r+1})]$ |
| No added visit, if $r+1=m$ | $A + b_r q$ |
| Insert $z_r$ if available | $A - a(s_{r+1}-z_r)M + vL_r$ |
| Insert $z_{r+1}$ if available | $A + vL_{r+1} + b_r[v+a(z_{r+1}-s_{r+1})]$ |

**Accounting.** A path whose first hit was at s would stop there under B. Relative to B, omitted checks strictly before s save v each and added checks strictly before s cost v each. This contributes the terms with $L_i$, including every visit on permanent failures. The first selected visit at or after s replaces the visit at s. It costs no extra visit fee even when later. Charge a for each update of delay and v for each **further** check. Losing a detection also costs q in residual. If a block waits to $s_{r+1}$, only its final group r can fail that check. Such failures recover at the next selected visit if one exists. At H the failure costs q instead. If the block ends at $z_r$, everyone in it succeeds there. These facts give the table.

**Proof of sufficiency.** Inside a gap a selected off-support visit clears every earlier unresolved positive path, since no disclosed negative can occur there. There are no new first hits in the rest of the gap. Move its first selected visit to the earliest available point in that gap and drop later gap visits. This weakly decreases cost and preserves detections.

Partition the competitor's omitted support indices into contiguous blocks. Split a block after any omitted index i with a visit at $z_i$. Assign this visit to the block ending at i. For every remaining block ending at r, the next support $s_{r+1}$ is selected. Assign the visit at $z_{r+1}$ if present to that block. No visit receives two assignments. Any unassigned added visit occurs after a retained support with no unresolved positive path. Its residual contribution is nonnegative.

By the preceding accounting, all fees for visits strictly before a path's dense first hit add across blocks, regardless of what later happens. For a path first hitting inside a block, compare delay, extra visits after its first replacement check, and lost-detection penalty with the isolated competitor for that block.

- A block ending at an inserted visit detects all of its groups there, exactly as in the third row.
- A block ending before a retained support detects all but its disclosed final-group failures at that support. If this is H those failures are permanent, exactly as in the second row.
- Otherwise those failures recover at the next selected point. If the following gap has an assigned visit this gives the last row. Without it the next visit is at least as late as $s_{r+2}$, so the first row is a lower bound.

Consequently the joint residual is at least the sum of the isolated block residuals. Necessity follows because every isolated competitor in the table is itself allowed. The argument includes ties and all-lost competitors.

### Step 2. Find critical runs by a monotone upper envelope

Define the prefix lines

$$
F_j(x)=\sum_{i=1}^j [a(x-s_i)n_i-vL_i],\qquad F_0(x)=0.
$$

For a fixed ending r the coefficient of $b_r$ in each test is independent of l. The remaining term depends on l only through $F_r(x)-F_{l-1}(x)$. Use $x=s_{r+1}$ for the no-insertion and following-gap tests. The latter also adds $vL_{r+1}$. Use $x=z_r$ for the preceding-gap test, adding $vL_r$. Thus the most demanding constant in each test family uses

$$
F_r(x)-\max_{0\le j<r} F_j(x).
$$

An index j attaining this maximum identifies the actual competing schedule, with $l=j+1$. If that schedule passes, every other start index in its family passes too. In particular the reduction preserves equality cases.

A deque suffices for the maxima. Start with $F_0$. In increasing order of r, query $z_r$ when present, then $s_{r+1}$, and only then insert $F_r$. Slopes increase strictly since every interior $n_r$ is positive. Queries increase because $s_r<z_r<s_{r+1}$ whenever $z_r$ exists.

- At insertion, remove the last line while its intersection with its predecessor occurs at or after its intersection with the new line. The middle line cannot strictly exceed both. Compare intersection abscissae by exact cross-products, since the slope differences are positive.
- At query, drop the front line while the second is at least as high there. Its greater slope keeps it at least as high for every later query. In the remaining deque the intersections are increasing, so the front now attains the maximum.

Each line is inserted once and popped at most once. There are at most two queries and three critical inequalities per ending. This gives linear arithmetic work and space in support size for the sweep. The [implementation](runs.py) uses exact fractions. The bound counts arithmetic operations, excluding initial sorting and the bit cost of large operands.

### Step 3. Count the disclosures

Each test has form $c + d b_r \ge 0$, with $d\ge0$. A negative constant with zero slope rules out any certificate in this family. Otherwise take the largest of zero and all $\lceil-c/d\rceil$ with positive slope per ending r. If the corresponding number of true negatives is available in every group, the sum is the exact minimum. Different r use disjoint cells. Only the critical inequalities are needed. The separate quadratic scan of all isolated runs is retained as a check.

## Why both insertion tests matter

Each example has one negative on the first path at its next support. The listed competitor is the only strict winner on the favorable completion.

| Grid | Hits | a, v | Winning schedule | Residual |
|---|---|---|---|---:|
| 0,1,2,3,5 | 1,2 | 2,7 | 0,3,5 | −1 |
| 0,2,3,6,8 | 2,3,3 | 1,5 | 0,3,6,8 | −1 |

The first inserts a visit before the next retained support. The second inserts one after. Checking only support subsets misses both.

**Why the disclosure restriction matters.** On grid 0 through 4, take first hits 1,2,3 and prices 1,5. Disclose failures at 2 and 3 for the first path, and 3 and 4 for the second path. Every single contiguous deletion has strictly positive residual, but retaining 0,2,4 costs 50 compared with B's 51, detecting all three. This excludes a direct extension of the run criterion to arbitrary post-hit observations.

## An unrestricted lower bound from disclosure prefixes

Any universal certificate must block every single support deletion. For deleting $s_i$ alone the deficit under persistent success is $vL_i-a(s_{i+1}-s_i)n_i$. Only paths first hitting at $s_i$ can affect it through disclosure. Let $u_1,\ldots,u_k=H$ be the support successors of $s_i$.

For each path consider a prefix of j consecutive true negative cells starting at $u_1$. Revealing any later cell while an earlier one remains unknown is ineffective for this competitor, since the unknown cell is a success on the favorable completion. Off-support cells do not enter. With $j<k$, a length-j prefix adds $a(u_{j+1}-u_1)+vj$ to residual. With $j=k$ it adds $a(H-u_1)+v(k-1)+q$, since the solve is lost. Include length zero.

A separate finite knapsack per first-hit group maximizes these penalties at each total disclosure budget. The least budget covering the positive deficit is the exact minimum for that deletion. Summing across groups gives the exact minimum for all singleton tests together, hence a lower bound for unrestricted certificates. When this bound meets the constructive next-support upper bound, the unrestricted minimum is proved. If the bounds differ, neither alone resolves the unrestricted minimum. The linear bound for the next-support family does not apply to this separate knapsack.

## Fitting-set check

The two published fitting sets give the same bounds independently of the previous fixed-spacing argument. No timing evaluation enters this calculation. The following pairs are zero-based fit-row index and revealed grid time.

| Task | All isolated tests | Critical tests | Prefix lower bound | Constructive certificate |
|---|---:|---:|---:|---|
| Letter | 24 | 7 | 2 | (20, 40), (23, 40) |
| ISOLET | 15 | 5 | 4 | (8, 65), (9, 60), (16, 60), (52, 65) |

For each task, `certificate_bounds(grid, hits, update, check, available)` returns the prefix lower count and an upper certificate as a set of pairs. Use the frozen prices and the true post-hit negative cells from fitting starts. A missing lower result means even every available disclosure cannot block the singleton tests. A missing upper result rules out only the next-support family.

## Reproduce

Run `python3 -B -m unittest -v test_runs.py` in this folder. [The tests](test_runs.py) compare [the solver](runs.py) to direct simulation over every schedule in 1,212 tiny configurations and 500 seeded irregular-grid cases. A further 1,500 seeded cases compare every critical inequality and its maximizing predecessor against the full quadratic enumeration, including rational prices and large integers. Another 160 cases compare the prefix lower bound with exhaustive disclosure search for the singleton tests. The counterexamples use no experimental results or timing measurements.
