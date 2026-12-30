# Static monitoring with only dense first hits

**Exploratory control.** Can a schedule chosen without seeing post-hit training match one fitted to complete paths? The [solver](censored.py) needs only the first hit or a miss for each start. [Robust](PROTOCOL.md) uses this rule on the fit partition at the common development prices. The earlier curvature studies remain frozen.

## Observation model

The sorted grid has L points, starting at zero and ending at H. Every schedule includes both endpoints and is fixed before an attempt. A selected check takes place only if no earlier selected check succeeded. An attempt costs $a$ per update plus $v$ per visit, with both prices strictly positive. Charge all attempts, including failures. Divide total cost by the number of detections. An undefined ratio with no detections counts as infinity when comparing schedules.

The dense record specifies that every check before its first hit failed. A dense miss fixes all checks as failures. Assume a passive observer on an unchanged path and allow arbitrary binary outcomes after each first hit. The uncertainty set therefore includes threshold recrossings. It need not describe all restrictions of a particular optimizer.

## Sharp bounds and a common adversary

Fix a schedule. A recorded first hit on a selected step forces detection there. If the first hit was skipped, the earliest possible detection is the next selected check. The latest outcome is complete failure after paying through H. Earlier detection weakly reduces work and weakly increases solves, so the ratio cannot increase. Both extremes are attainable.

- For the lower bound, each successful path stays above threshold from its first hit onward.
- For the upper bound, each successful path crosses once and never returns.

These same two completions attain the bounds **simultaneously for every schedule**. Hence even if an adversary must select a single completion before the schedule is chosen, the worst attainable optimum equals the minimum of the upper bounds. Any distribution over fixed schedules is also subject to that common adverse completion. Its ratio of expected cost to expected solves cannot improve on the deterministic minimum because the expected residual at that minimum is nonnegative for every component.

A skipped first hit contributes precisely one disagreement, whether the schedule detects a later hit or misses the path entirely. Dense first hits therefore identify empirical first-hit disagreement exactly even when the cost and solve count remain uncertain. The upper bound treats every disagreement as a lost solve.

## Exact minimization

Let n be the number of starts. On the adverse completion let C and S denote total cost and detections. For a candidate price q per detection, minimize C − qS. A naive total charges all n starts to H and all selected checks. A selected step j with dense first-hit count nⱼ saves all subsequent work on those nⱼ starts and earns a credit q for each. If k selected checks are strictly later, the saving per detected start is (H − j)a + kv + q. The check at j is paid.

Scan grid points backwards. Start with score nHa at k = 0. At each point a state records the minimum score and its mask for k later selected checks. A skip keeps the state unchanged, except at the two mandatory endpoints where skipping is forbidden. Selecting j advances k to k + 1 and adds

$$
n v - n_j \big[(H-j)a + k v + q\big].
$$

Every earlier transition depends on the suffix only through k. Each state can therefore discard every higher score. A tie keeps the smaller bit mask, since adding the same earlier bits preserves the ordering. The first optional time has the low bit. After processing zero, minimize over the remaining states. A pass takes O(L²) arithmetic operations and O(L) retained states, excluding the input tally. Bit masks and exact integer operands grow with the input.

Start q at the dense ratio if any hit was observed. The residual minimum cannot be positive because the current schedule attains zero. Zero certifies optimality. A negative value yields a schedule with detections and strictly lower ratio. Replace q by that ratio and repeat. Each price uses integer cross-products after converting rational prices to common units.

There can be at most as many strict improvements as dense successes. To see this, let the current minimizing schedule have S detections at q, and lower the price to its own ratio q′. Any competing schedule with S′ ≥ S changes its residual relative to the current one by (q − q′)(S′ − S) ≥ 0. It cannot strictly improve at q′. Thus successive strict improvements must have strictly decreasing positive detection counts. The initial dense incumbent need not itself be a minimizer of the first residual.

## Checks and interpretation

`solve(hits, grid, update_ns, check_ns)` returns selected times. `bounds(hits, grid, schedule, update_ns, check_ns)` returns the lower and upper prices as exact fractions. Use positive integer or Fraction prices. None denotes a missing first hit on input and an undefined ratio on output. With no dense hits every ratio is undefined and solve returns just the endpoints by the mask tie rule.

The [synthetic tests](test_censored.py) independently enumerate post-hit histories and schedules, compare exact optimization with exhaustive search on irregular grids, and cover ties, large integers, misses and malformed grids. Run `python -B -m unittest pace.test_censored` from the project root.

For an empirical comparison, freeze the same development prices for both methods. Supply only dense first hits from the fit partition to this control. Compare its fixed schedule with the complete-path baseline on separate, unchanged trajectories, retaining misses and delayed detections. The upper bound is sharp on the stated empirical uncertainty set. It gives no population risk control, measured time saving or preservation of secondary accuracy.
