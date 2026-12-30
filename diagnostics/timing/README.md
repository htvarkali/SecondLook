# A price for waiting

Let $T$ be the first monitored hit by 80, with infinity for no hit. Under a **common** checkpoint $t$ and compulsory fee $h$ on every survivor, the clairvoyant can either abandon immediately or continue to the known hit. For a proposed cost per solve $r\ge0$ its minimum work minus $r$ times success is

$$g_t(T;r)=\min(t,T-r)+h\,1\{T>t\}.$$

An early hit is compulsory, a later hit is taken if its remaining work is less than $r$, and a miss is always abandoned. On a panel containing a hit, the sum is nonpositive exactly when the target is attainable. Indeed, the total is the minimum over all choices of later hits. Any zero-solve choice costs strictly positive work. Alternatively, given a number of later solves, take the shortest delays first and minimize the resulting ratio over counts. This is a [reservation-value calculation](../RELATED.md). With no solves possible the ratio is undefined. For at least one survivor and one hit the maximum allowable fee is the negative total free residual divided by the survivor count. A negative cap rules out even a free signal.

## Moving a common decision

Moving from $t$ to $u>t$ gives, on exactly the same starts,

$$\sum_i(g_u-g_t)=\sum_i\min(u-t,\max(0,T_i-r-t))-h\,\#\{i:t<T_i\le u\}.$$

Subtract the two clipped terms and count the survivors no longer charged. At zero fee earlier weakly dominates. With positive fees an interior **common** checkpoint can win. For hits 10, 10 and one miss, $h=4$, the optimum costs per solve at 5, 10 and 15 are 18.5, 17 and 19.5. For a clairvoyant allowed to choose a different checkpoint per start, the residual minimum is instead attained at an endpoint. Before a hit it is nondecreasing in the checkpoint. From the hit onward it is constant. Thus take the first or last checkpoint, whichever is cheaper for that start. Choosing with knowledge of the future is infeasible in deployment. This observation gives no optimal stopping rule for a learned agent.

## Historical calculation

Run `python -B -m diagnostics.timing` at repository root. The [240 rows](frontier.csv) cover 15 checkpoints, two prices and eight settings, holding the seed-zero TimeCheap comparator at update 10 throughout. The 15% saving is feasible for a perfect free signal in 6 of 8 settings at update 5, then 4 at 10, 15 and 20. At fee four the counts are 3 at each of those times. The two final columns are the **total** work and fees avoided for a five-update delay at the fixed target, blank at 75. The cost threshold, optimum and cap are per solve, per solve and per purchase respectively. Decisions use exact fractions before rounding. These are post hoc properties of spent wave-0 records.

The tests enumerate every subset on small panels, check the decomposition at every adjacent pair and include deadline ties and panels without any hits.
