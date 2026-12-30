# Would a saving survive cheaper validation?

**Proposed follow-up on released evidence only.** This sensitivity model asks how dependent a measured advantage is on the price of validation. The 8,000-example panel was intentionally expensive. The training sets, architectures, image partitions, stopping decisions and physical clocks stay fixed. This calculation cannot resolve transfer to new data or hardware.

[Source](transfer.py) · [Synthetic checks](test_transfer.py) · [Original decision](PROTOCOL.md)

## Prespecified comparison for the follow-up

Multiply each measured validation time by the same fraction $z$ between zero and one. Keep setup, training and every other measured cost fixed. Use the faster repriced dense control separately on each start, deliberately giving the reference hindsight. For the new joint rule, require the original primary and integrity gates to have passed. Also require the three-look method to retain at least 5% savings at $z=1/4$ in every cell, with identical solves, stopping steps and secondary scores versus both controls and at least one solve in each cell. This compares to an ideal fourfold acceleration of all validation. This is a stress test. Undefined cells fail the new joint rule. No new significance test is planned.

Tabulate the other screened and sparse policies separately, requiring the same agreement to compute matched costs. A different stopping time can still be useful in applications that tolerate delay. Report actual unequal-stop costs separately using the original timing study. Include every failed attempt. A common number of successes cancels in the ratio of total costs per success.

## Exact calculation

For a receipt with total wall time $W$ and validation time $V$, use the affine bill $C(z)=W-V+zV$. For method $a$, define

$$
g_a(z)=\sum_i C_{ia}(z) - 0.95\sum_i\min\{C_{i,\text{dense}}(z),C_{i,\text{twin}}(z)\}.
$$

A minimum of affine functions is concave, so $g_a$ is convex and piecewise affine. The feasible prices satisfying $g_a(z)\le0$ form a closed interval, possibly empty or a singleton. It need not be a suffix of the price range. Split at the in-range intersections of each control pair, evaluate endpoints and interpolate sign changes exactly. This requires at most one interior split per start instead of enumerating all control combinations. Each measured nanosecond enters as an integer and only the table display uses floating point.

The hypothetical cheaper clock leaves the candidate's order generation and cutoff computation in its bill. Uniform repricing might be unrealistic for different batch sizes or synchronization overhead. An actual test of generalization would need new matched training with smaller validation burdens and a full training horizon on another task, frozen separately. This exercise cannot overturn an earlier failure or qualify as a new empirical replication.

## Secondary check on first-hit risk

For each solved dense start, fix its canonical correctness vector at the first successful check. An unsolved start has no first hit to miss. For the one-look and three-look plans, compute the exact chance of rejecting that vector under a hypothetical fresh uniform order. Sum over starts within each cell. By linearity this is the expected number of first hits missed. The union bound gives the same sum as an upper bound on the probability of any first miss in the cell. No independence among starts is needed. Report the number of dense successes alongside each sum. These calculations are exploratory and do not alter either decision.

At look $j$ and count $g$ at or below the cutoff, let $a_{jg}$ count binary prefixes first rejected there. Count all prefixes of that length and subtract the disjoint sets rejected earlier.

$$
a_{jg}=\binom{t_j}{g}-\sum_{i<j}\sum_{u=0}^{c_i}a_{iu}\binom{t_j-t_i}{g-u}.
$$

Out-of-range binomial coefficients are zero. With $h$ correct positions in all $N$, each such prefix has $\binom{N-t_j}{h-g}$ completions. Divide the sum of all rejected completions by $\binom{N}{h}$. This uses a direct convolution independent of the optimized screen implementation. Verify the conditional rates are at most 1%. A disagreement in recorded predictions would limit the result to hypothetical fixed vectors. An order-sensitive training path would require a different argument.
