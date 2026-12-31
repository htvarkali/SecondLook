# Questions for independent review

This is an open review guide. No external referee has endorsed the results. Source files are linked so that a reader can challenge each claim separately without reconstructing the timing environment.

## Mathematical checks

| Claim | Smallest useful challenge | What would refute it |
|---|---|---|
| [Inclusion criterion](../sequential/MATROID.md) | Trace the transition from saturation to a coupling and from all weights to deletion and contraction. | A valid search tree that charges the same smaller set twice, or an uncovered minor or boundary case. |
| [Two-level optimum](LEVELS.md) | Derive the quota weights independently. Check zero targets, ties for the minimum, and extra sound groups. | A nonmonotone quota tail or a surplus placement requiring a previously unvisited group under the shared randomness. |
| [Three-level example](GROUPS.md) | Verify the exact policy on each deficient subset and price the shadow restricted to a sound singleton. | A placement with expected saving below $87/20$ or a missing shadow term. |
| [Shifted bidding](SHARED.md#2-exact-cost-of-bidding-with-a-shared-fixed-charge) | Check the change of variables in the equalizing bid law and the integral of the survival law. | A threshold violating the advertised ratio, or a bid list with mean cost below the dual certificate. |
| [Chained calendars](SHARED.md#3-chaining-snapshot-deadlines) | Trace a purchase crossing a stage boundary. Verify the inactive reference with an early repair, the disjoint bills and the order of limits. | A charged interval lacking its full dummy block, a purchase charged twice, or dependence of the input on the randomized rule's private coins. |

The [formal proof guide](proofs/README.md) lists which implications have a kernel check and which remain informal. A machine proof of a conditional implication does not establish the assumptions or historical priority. For priority, compare [the nearby results](PRIOR.md) and [the original scope audit](../sequential/PRIOR.md), including formulations with other terminology.

## Empirical checks

1. Recompute each first crossing, including exhaustion, from the dense audit lists. Delay has its own first eligible step. Reselect the fastest aggregate exact control inside each paired bootstrap draw.
2. Inspect [the native call](net.cpp) for any precomputed validation results outside the timer. Check cold buffer costs, sorting, changed tile order, expiry of cross-products and the final pass.
3. Stress the [numeric bounds](PROTOCOL.md) against large integer inputs. Compare a separate trainer at the same rounding points. Dense and cached paths sharing a bug in the training step could agree on every decision.
4. For an external replication record CPU, compiler, library, seed order, software revision, inputs, policy digest and every observation. A new machine running the same code alone cannot establish generality to deployed workloads.

## Minimum-product follow-up

Verify the [time-window identity](LOCALITY.md) against the [unit commitment and submodularity precedents](LOCAL_PRIOR.md). The minimum holds within the stated choice of two kernels, conditional on the row counts. It does not constrain all exact algorithms. Check the full-panel sorting boundary, counting windows after the last check, and the distinction between a prefix cost and the cost of finding the prefix. Reconcile [the reconstructed arithmetic](ACCOUNT.md) with the raw counters. Then compare each [follow-up observation](STRESS.md) with the fastest of all seven exact controls before focusing on the same-order comparison.
