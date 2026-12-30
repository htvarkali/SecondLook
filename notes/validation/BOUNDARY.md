# How many outcomes determine the entire price interval?

**Question.** The time to run validation can change relative to the time for an update. For which relative prices does checking every distinct first crossing remain optimal? Can a small signed set of later observations prove the exact answer, including where the schedule **stops** being optimal?

**Development result for review.** On the two fitting logs the minimum increases from 2 and 4 post-hit cells at the recorded prices to **9 and 19** to determine the entire optimality interval. Each interval needs exactly five disclosed successes. A rule that discards every positive disclosure is valid for the fixed-price question and can be inadequate for this one.

## The price boundary

Use the [finite observation model](SEPARATION.md) with integer grid times. Normalize update cost to one. Let $\lambda\ge0$ be the price of one validation in update units. For a schedule $A$ write $(U_A,V_A,S_A)$ for total updates, visited checks and detections. Zero solves cannot win. The reference $B$ checks both endpoints and every finite first hit. On a completed log B is optimal exactly when every rival has

$$
G_A(\lambda)=(S_B U_A-U_B S_A)+\lambda(S_B V_A-V_B S_A)\ge 0.
$$

The intercept is nonnegative because $U_A\ge U_B$ and $S_A\le S_B$. A negative slope requires omitting an interior first hit. Otherwise B is contained in A and no row can save a check. Such an omission strictly increases updates for at least one row, so every downward line has positive intercept. There are finitely many lines. The optimality set is $[0,\lambda_*]$ with $\lambda_*>0$ the least root of a downward line, or all nonnegative prices if no line slopes down. Ties count as optimality.

## Minimum number of disclosed cells

A certificate must give the **same optimality interval on every compatible completion**. A bit costs one and reports the status of one named cell after its row's first hit. It cannot imply anything about another cell. The first-hit times, grid and prices are free inputs. The minimization is retrospective.

For finite $\lambda_*$ let $K^-$ be the fewest disclosed misses making B universally optimal at $\lambda_*$. For any rival A on the actual complete log, let $P_A$ contain the named first detections strictly later than the corresponding dense hits. A row lost at the horizon contributes no cell. Then the minimum signed certificate size is

$$
K^-+\min_{A:\ G_A(\lambda_*)=0,\ G'_A<0}|P_A|.
$$

**Lower endpoint of the uncertainty about the boundary.** Complete every unknown post-hit cell to success. All rivals now have their best possible residuals. Positive disclosures are redundant for proving optimality at $\lambda_*$. Therefore every exact certificate needs at least $K^-$ negative cells. Conversely these suffice to rule out a smaller boundary on any completion.

**Upper endpoint.** Complete every unknown post-hit cell to failure. Only the disclosed successes can help a rival. An exact certificate forces this completion to have the same finite boundary, so some downward line ties B there. Move from this completion to the actual full log. Only failures can turn into successes. The rival's residual cannot increase, yet it cannot become negative since B is optimal at that price on the full log.

Each strictly earlier stop would save positive work. Each additional detection, including one at H without a work saving, would reduce the residual by at least $U_B+\lambda_* V_B>0$. No improvement on any row is possible. Thus this rival has the same stops and detections on both logs, hence the same line. Every one of its actual late first detections was explicitly disclosed. This proves the second lower bound.

Conversely, disclose those detections for a minimizing tied rival. They suffice to make that rival stop no later and solve no less often on every completion, so it wins strictly at every price above $\lambda_*$. Together with the negative witnesses the desired interval follows. The two sets use opposite signs and do not overlap.

**Unbounded case.** No upper witness is necessary. Every finite root is at most $S_B n H$ because the intercept is at most $S_B n H$ and a negative integer slope has magnitude at least one. The exact answer is the minimum negative certificate at price $S_B n H+1$.

**Boundary cases.** The positive count may vanish even for a finite endpoint. On grid 0,1,2 with first hits 1,2,2,2 and the early row missing at 2, the endpoints-only rival has residual $11-\lambda$. The single disclosed miss determines the boundary 11. All its late detections are absent. Also, the sum formula prices individual cells. A [purchased continuation prefix](PREFIX.md) can expose both signs at once. Its minimum price need not split into a sum.

## Exact fitting-set calculation

| Task | Original $v/a$ | Boundary $\lambda_*$ | Minimum misses | Minimum hits | Total / available |
|---|---:|---:|---:|---:|---:|
| Letter | 3972/7121 | 9/11 | 4 | 5 | 9 / 458 |
| ISOLET | 624823/1132307 | 55/53 | 14 | 5 | 19 / 86 |

On Letter the reference has $(2830,246,64)$. One critical rival checks 0 and every grid point from 40 through 80, giving $(2875,191,64)$. It trades 45 extra updates for 55 saved validations. On ISOLET the reference has $(4690,362,40)$. Checking 0 and every grid point from 60 through 80 gives $(4745,309,40)$. It trades 55 extra updates for 53 saved validations. All counts aggregate the 64 fitting starts per task.

[The implementation](boundary.py) enumerates 32,768 schedules per completed table, then uses the [general solver](certify.py) to minimize negative disclosures at the exact rational boundary. [The replay](price_replay.py) also verifies both extremal completions by enumeration. The separate [singleton-deletion lower bound](RUNS.md) matches 4 and 14. Neither task admits a certificate consisting solely of next-support misses at its boundary. The restricted linear verifier therefore has a real limitation on the same development data where it succeeded at the fitted prices.

[Small-grid tests](test_boundary.py) independently evaluate all complete binary logs with two rows on two four-point grids, including failures. For each full table they search partial transcripts in increasing size and test compatibility directly across completions. The fitting calculation uses the released training records only. The result is conditional on a common price ratio, a fixed trajectory table and passive checks. A different device could change trajectories, price variation or setup times. No transfer or elapsed-time claim follows.

## Prior results and remaining claim

The affine breakpoint argument is standard parametric optimization. See [Adler and Monteiro, Proposition 2.4](https://adler.ieor.berkeley.edu/ilans_pubs/parametric_lp_1992.pdf#page=5) for related active-slope characterizations. [Dürr et al.](https://arxiv.org/abs/2404.17214) use inclusion and exclusion thresholds under uncertain weights for a nonadaptive query problem. Here one global price changes while the unknown entries are transient detection outcomes.

Encoding a miss as one makes $\lambda_*$ monotone. [Gupta and Manoj, Definition 4.3, Algorithm 2 and Lemma 4.5](https://arxiv.org/pdf/2204.01224#page=6) already combine two threshold certificates for a monotone value. The disjoint-sign split is an elementary consequence. The narrower candidate is the **exact characterization of the positive side by late detections of a tied rival**. A search across parametric sensitivity, optimality intervals, uncertain set selection and monotone certification did not locate this exact identification. This is not evidence of priority.
