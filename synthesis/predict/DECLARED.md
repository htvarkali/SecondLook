# Rule and criteria, written before the forecasts were computed

Claude wrote this file before running any code that fits prices, makes a forecast or compares
one with a timing. It is a within-session declaration, not a preregistration. The outcomes were
not hidden: all five live studies are published, and the headline savings, including the
−14.52% result on noisy CIFAR-100 and the residual replication, had already been read. No
threshold below was chosen with a computed forecast in view. This is an archived replay in time
order.

## Question

Two policies check the same start at the same updates and stop at the same one. `full` scores
all 6,000 images from a calibrated late start. A screen may reject a failing check early. For
which cells can the sign of the change in total wall time per verified hit be stated from
earlier sessions alone?

- **Estimand.** 100 × (1 − total time of the screen / total time of its reference) over the
  starts of one cell. With equal stops the hits cancel.
- **Unit.** The start, paired across arms. Starts in a session share a device, a panel and any
  drift. Cells in a session share a reference arm. The number of sessions is what limits any
  claim about a new session.
- **What a forecast may read.** From the target session: images scored, reads and check counts.
  No duration. From earlier sessions: everything. A forecast is therefore conditional on the
  stopping times, which a real user would also have to predict.

## Forecast

1. A screen saves c U − r R − A per start, for U images not scored, R extra reads and one setup.
   Training and any fixed cost per check cancel. Fit c, r, A ≥ 0 by least squares on the source
   session's screened starts.
2. Predict each reference duration by a straight line in the number of checks, fitted to the
   source session's reference arm.
3. Add run-to-run noise from the only identical-work pairs in the optimized implementation, `fast` and `twin`
   in the synchronization study: their relative differences by task, with random sign.
4. Resample source starts and noise together, 4,000 draws, seed 1. Report the central 95% range.

| Target | Source | Status |
|---|---|---|
| Adaptive study, plain network, 24 starts per task, 3 screens | Synchronization study, `one` and `pair` | in domain |
| Residual replication, 36 starts per task, 5 screens | Adaptive study, residual network, 8 starts per task | in domain |
| Adaptive study, residual network, 3 screens | Synchronization study | out of domain: new network |
| Plain packed study, `fixed`, `fresh`, `history` against `packed` | Synchronization study | out of domain: new batching, optimizer code and, for two arms, a new order at every check |

**Decision.** Say `saves` if the whole range is above zero, `loses` if it is below, otherwise
abstain. Always abstain out of domain. The out-of-domain ranges are still printed, to show what
abstaining avoided.

## Criteria

The forecast fails if any of these happens:

1. A decided in-domain cell has the wrong recorded sign.
2. The 95% range misses the recorded saving in more than 1 of the 6 plain cells or more than 1
   of the 10 residual cells.
3. No in-domain cell is decided, so the rule is empty.

The comparison rule is `always saves`.

## Earlier failures to explain, without refitting

- The adaptive study on noisy CIFAR-100. Split the forecast error into the price range and the
  noise range, and say which one, if either, is large enough.
- The synthetic pilot, 10 of 12 misses at a tolerance of two points. For each condition compute
  the 95% t interval of the mean paired block saving over six blocks. Count the misses the block
  scatter alone could produce, and the conditions whose half-width exceeds two points.

An explanation that fails is reported as such. Nothing is changed after the first run without a
`post hoc` label.
