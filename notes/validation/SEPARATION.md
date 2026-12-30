# Certifying a schedule from arbitrary disclosures

**Proposed result for review.** The [linear test](RUNS.md) uses only misses at the next distinct first hit or horizon. Here a miss can be anywhere after its row's first hit. This includes gaps with several successive misses on the same row. The [hardness result](HARDNESS.md) explains why this generalization matters.

## What the verifier can see

There are $n$ rows and $T$ grid points including the required checks at 0 and $H$. A row is one fixed trajectory. Its first dense hit is $h_i$, or infinity on failure. Every earlier cell fails, that first hit succeeds, and later cells are freely specifiable unless disclosed. Checks have no effect on future states. Charge $a>0$ per update and $v>0$ per visited check. The reference $B$ visits the endpoints and all finite first hits. Its work $W_B$ and positive detection count $S_B$ are invariant. A candidate fixed schedule $A$ beats it exactly when

$$
G(A)=S_B W_A-W_B S_A<0.
$$

The strict inequality handles ties and zero detections. For a supplied set of true misses $X$, set every unspecified post-hit cell to success. This minimizes every competitor's work and maximizes its detections simultaneously. A supplied success cannot improve this bound. Write $G_X$ for the resulting residual. Verifying universal optimality is equivalent to checking $\min_A G_X(A)=0$, since $B$ itself attains zero.

## Separate or certify

Let $L_p$ be the **set** of rows with $h_i>p$, including permanent failures. Let $D_p$ be the rows with a disclosed post-hit miss at time $p$. Immediately after a selected visit at $p$, the rows still running have the form

$$
L_p \cup U,\qquad U\subseteq D_p.
$$

Earlier hits still running must have just failed. The two sets are disjoint. At zero the state is empty and work is $nv$. Given a state at $p$, take any $q>p$ as the next visit. Add work and update the state by

$$
[a(q-p)+v]\cdot(|L_p|+|U|), \qquad U'=(L_p\cup U)\cap D_q.
$$

All remaining live rows at $q$ outside $U'$ have first hits later than $q$. Thus identical states have identical continuation costs and terminal detections under any common suffix. Keep only the cheapest prefix per state. At $H$ the solve count is $S_B-|U|$. Minimize the integer residual over these terminal states. This proves the recurrence by induction and returns a violating schedule whenever the reference fails.

If $w=\max_p |D_p|$, there are at most $T2^w$ states and $T^2 2^w$ transitions. A second bound uses $\ell$, the largest grid-index distance from a first hit to a disclosed miss on the same row, or zero for no misses. At a fixed $p$, survival for the rows of $D_p$ depends only on the selected positions from their earliest first hit through $p$. The visit at $p$ is fixed. Hence $2^{\min(w,\ell)}$ suffices in both bounds. These are counts of states and transitions. Bitset intersections, counting bits, integer arithmetic and storing explicit schedule tuples in [the reference code](certify.py) carry additional costs. The counts do not bound the number of calls during minimum-certificate search.

## An obstruction with at most one cell per row

For any winning rival on the optimistic completion under $X$, take its first detection on each row. Collect those detections strictly after the dense first hit into $F$. Ignore any disclosed positives. Every valid certificate of true misses must include a cell in $F$.

**Proof.** Suppose another set of true misses $Y$ contains none of these cells. A row detected at its first hit keeps that opportunity. A row detected later also keeps that opportunity on the optimistic completion for $Y$. Either can stop sooner. A row already lost cannot cost more than running to the horizon. Therefore $G_Y(A)\le G_X(A)<0$. This argument does not require $X\subseteq Y$. It gives a global constraint, including when $Y$ drops a previously disclosed miss.

Use the obstruction in three ways.

1. **Retrospective minimum.** With the complete log available, intersect $F$ with the actual misses. An empty intersection gives a rival that wins even on the complete log. Otherwise every certificate must hit that intersection. Solve for a minimum hitting set on the constraints collected so far, separate it, and repeat. A new constraint excludes the current proposal, so the finite algorithm terminates. A passing proposal is both a valid certificate and a lower bound from necessary constraints. The hitting-set search can be exponential.
2. **Blind batches.** Query every remaining cell in $F$ without looking up the true misses in advance. Remember both outcomes. The batches are disjoint. On a certifiable instance each must meet every certificate in a true negative. Thus the number of batches is at most the minimum certificate size, and total cells requested are at most that size times the largest batch. If the frontier empties while a rival wins, certification is impossible.
3. **Continue from a first-hit state.** A disclosure at $t$ may require computing its entire prefix. A necessary constraint then requires paying far enough on some row in $F$. The [prefix analysis](PREFIX.md) gives the exact offline price and a competitive online procedure.

## What this borrows

The generic solve-and-separate approach is [implicit hitting set](https://arxiv.org/abs/1102.1472). The [priority review](QUERIES.md) covers verification, submodular covering, and adaptive search. The schedule-specific step is identifying a global obstruction from **only the first observed late detections** and computing it through the survivor states. This is a candidate specialization. An equivalent formulation elsewhere would narrow the claim further.

## Checks

[Tests](test_certify.py) compare the solver to independent direct enumeration of schedules and disclosures. They exhaust all remaining completions on five tiny families. On 500 seeded cases they also compare offline prefix prices against every row-prefix choice, check the online dual bound and verify impossible cases. Inputs are deliberately small. These tests can find mistakes and cannot replace the arguments above.
