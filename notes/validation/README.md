# How many checks after stopping are actually necessary to certify the fitted schedule?

**Follow-up.** See the [current research and review status](INDEX.md) for the broader linear test, the general hardness result, and [how much of the search argument was already known](QUERIES.md). The argument below is the original sufficient regime.

**Supplementary analysis of the two fitting sets, developed after seeing the freeze.** No selection or alteration of the timed study. Keep the two empirical prices fixed as external inputs. Each log gives 64 first-hit times or failures. Ignore the published optimizing schedules, unobserved outcomes and any information the clocks might indirectly convey. A disclosure is one true binary threshold result at a named path and time **after** its first hit. Its location carries no additional information about any other cell.

**Result.** For Letter, two disclosed misses suffice to prove optimality among all 32,768 fixed schedules for every remaining binary continuation. For ISOLET, four suffice. These numbers are minimal under the stated observation model. They certify an empirical minimum of the **modeled** work per detection. This is a hindsight certificate size. Finding the right cells online, training to reach them, and verifying the certificate all have costs.

## Why positive disclosures never help this certificate

Use the support schedule B, which visits both endpoints and every distinct observed interior first hit. B has fixed cost and solves under every continuation. For any proposed disclosures the best possible completion for every competing schedule sets **all unspecified post-hit outcomes to success**. This moves detections earlier or turns a failure into a detection. It never increases work or decreases detections. Thus B is optimal for every compatible completion exactly when it minimizes the ratio on that one favorable completion. Disclosing an additional success cannot change the favorable completion. The [minimax problem](../../pace/CENSORED.md) instead sets all unknown outcomes to failure. An optimal minimax decision need not win on every completion.

Without post-hit disclosures, consider removing one interior visit t with h first hits there and L starts whose first hit is later or absent. Write u for the next visit, a for update cost, v for check cost. On the persistent completion the change in total cost is

$$
a(u-t)h - vL.
$$

The h starts make a later visit in place of the removed one. Only the L other starts save a check. The number of solves is constant. A negative value disproves universal optimality. Conversely, if every such change is nonnegative, B is optimal for every completion. On the persistent completion move any check that covers new hits to the latest first hit it covers, or delete it if it covers none. Preserve the mandatory endpoints. In a schedule restricted to support, delete omitted times from earliest to latest. Each deletion moves at least the original mass h to the same next visit u while L is unchanged. It can only cost more than deleting that time alone. This uses the classical deletion logic for [costly monitoring](https://csaws.cs.technion.ac.il/~shaulm/papers/pdf/Finkelstein-Markovitch-aij2001.pdf#page=8). The additional issue here is certifying a schedule despite possible recrossings.

## Lower bound after disclosing cells

For the three offending times below, the next two support visits are t+5 and t+10. Consider the competitor that skips only t. Disclosures in other first-hit groups do not affect it. With at most one disclosure in this group, even a negative at t+5 can increase its favorable cost by at most 5a+v, since t+10 is then available. Other cells have no greater effect. The competitor still strictly wins and the denominator is unchanged. Each disjoint group therefore needs at least two disclosures.

| Task and first hit | Single deletion cost change | Upper bound with one disclosure | Two negative cells, zero-based fit index at step |
|---|---:|---:|---|
| Letter 35 | −4,055,256 | −1,205,712 | 20 and 23 at 40 |
| ISOLET 55 | −17,113,764 | −4,541,048 | 9 and 16 at 60 |
| ISOLET 60 | −23,438,250 | −10,865,534 | 8 and 52 at 65 |

The table uses integer price units derived from nanosecond measurements. Its values are modeled costs, not observations of the timing arms.

## Matching upper bound

Reveal precisely the cells listed. On the resulting favorable completions, exhaustive enumeration shows B ties for the minimum on Letter with 15 other schedules. The optional checks at 60, 65, 70 and 75 are never reached. B uniquely minimizes the ISOLET cost. The smallest strictly positive total cost gaps are 1,643,832 and 1,707,182 respectively. All competitors detect the same 64 and 40 hits respectively in these particular favorable completions. There are 458 and 86 possible post-hit cells. The witness locations were selected retrospectively from those complete paths. This does **not** imply a prospective reduction from 544 to six training operations.

## A general condition that gives the exact minimum without enumerating masks

Here is a sufficient regime for a closed-form certificate size. Let the grid spacing be $g$. For each interior support time write $d_t=vL_t-a(u_t-t)h_t$, using the definitions above. Let $D$ consist of times with $d_t>0$ and define $k_t=\lceil d_t/(ag+v)\rceil$ there. Assume at least one observed hit. For every $t$ in $D$ suppose

1. The next $\max(2,k_t)$ consecutive grid points after $t$ belong to the support schedule.
2. $d_t\le ag h_t$.
3. At least $k_t$ paths with first hit $t$ actually fail the check at $t+g$.

Then the minimum number of named post-hit disclosures certifying B as a universal optimizer is $\sum_{t\in D}k_t$.

**Lower bound.** Delete just $t$. On the favorable completion with fewer than $k_t$ disclosures in this first-hit group, every path in the group is detected by the $k_t$-th successor at the latest. Each additional delay of one check requires a distinct disclosed failure and adds $ag+v$. Other groups still see their first hits. The original cost advantage $d_t$ is not exhausted, and detection counts agree. The lower bounds sum because the groups are disjoint.

**Upper bound.** Reveal $k_t$ of the specified failures per group. First compare any competitor with B under persistence. Move off-support visits left or drop them as described above. This weakly lowers persistent cost. For each affected time, membership of $t$ and $t+g$ is unchanged by this operation, because the next grid point after each belongs to B. In the resulting support subset, each omitted $t$ saves $vL_t$ in checks and incurs at least $a(u_t-t)h_t$ in delay. The check accounting follows because a persistent path with first hit s visits exactly one check plus the number of scheduled times strictly before s. For a permanent failure it visits every scheduled check. Thus losses against B can only arise from omitted positive deficits.

If both $t$ and $t+g$ are omitted, the $h_t$ paths wait at least one more grid interval, covering the deficit by condition 2. Otherwise if $t$ is omitted but $t+g$ retained, return to the original competitor. Each revealed failure adds at least one interval and one visit relative to its own persistent history. The following grid point exists, and a path that never recovers still pays through the horizon. This adds at least $k_t(ag+v)$ for that group. Charges are on distinct first-hit groups. Any lost detections further favor B. Thus the competitor cannot be cheaper per detection, even on its favorable completion.

In these two applications $g=5$ and every positive deficit has $k_t=2$. The hypotheses hold for all three offending groups, including the adjacent ISOLET times. The formula concerns verification with named witnesses. It is silent about how many queries a search algorithm must spend locating them. The analysis adapts existing inspection and fractional optimization ideas. Originality requires further review.

## Check the proposed result

This proposal uses fitting paths only. The full search and proof remain open to independent review. The [original discussion](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8213070572) includes the exact output checks. The [search extension](SEARCH.md) distinguishes the cost of locating witnesses from the cost of verifying them. No assertion of priority is made.

Run from the repository root using the Python standard library. The [fitting records](../../pace/results/paths.jsonl) were collected before the separate evaluation.

```sh
python -B notes/validation/minimal.py pace/results
python -B notes/validation/toy_witness.py
```

The first script computes the support schedule from first-hit times. It reads the fixed prices, verifies only the six proposed post-hit cells and exhausts every static schedule on the optimistic completions. The second checks the formula on 223 small synthetic configurations with at least one positive deficit.
