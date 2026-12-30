# How much of the validation saving survives a quarter price?

Probe 3 | validation | 1

This is an exploratory pre-analysis proposal on [released timings](../trial/results/REPORT.md). The [method](../trial/TRANSFER.md) and [script](../trial/transfer.py) exist, but the computation awaits paired approval of this text. It adds no training, timing run or tuning.

## What is already settled

The joint rule **fails**. The original [four-cell rule](../trial/PROTOCOL.md#decision-rule) did not pass: 3 of 4 cells passed, because the CIFAR-100 residual lower interval endpoint was not positive. The audit flagged 0 discrepancies, but that does not repair the timing failure. The follow-up requires the original pass, so no result here can reverse it.

## Exact criterion

Multiply each measured validation time by one quarter and keep all other wall time fixed. Apply this to Multi and both dense controls. For each start, take the faster repriced control, dense or twin, then sum over the cell's 16 starts. This per-start envelope gives the reference hindsight and differs from the original mean control. For prices z in [0,1], the sum of per-start minima of affine control costs is concave and piecewise affine. Multi cost minus 0.95 times this envelope is convex, so its nonpositive set is a closed interval, possibly empty or a singleton.

A cell passes this secondary test only if:

- the Multi total is at most 0.95 times the envelope total at one quarter;
- every start matches both controls in solve status, stopping step and secondary score;
- the cell has at least one solve.

Every failed attempt stays charged. A disagreement or zero solves makes savings and the price interval undefined, and the cell fails. The joint decision needs all four cells to pass plus the original primary and integrity pass. No new significance test is planned.

## Prediction

**Point prediction: exactly 2 of 4 cells pass**, the two residual cells. **Rival: 3 of 4**, adding CIFAR-10 plain. A count of 3 refutes the point prediction. A count of 0 or 1 refutes both.

This is an informed guess from previously seen totals, not a blind forecast. The released report shows matching outcomes for Multi in every cell, with 16, 16, 16 and 2 solves. Hand arithmetic on its rounded arm totals, using the lower control total instead of the per-start envelope, gives:

| Cell | Multi ms at quarter price | Lower control total | Saving |
|---|---:|---:|---:|
| CIFAR-10 plain | 5,203.67 | 5,673.25 | 8.3% |
| CIFAR-10 residual | 11,236.46 | 14,138.64 | 20.5% |
| CIFAR-100 plain | 10,869.81 | 11,182.53 | 2.8% |
| CIFAR-100 residual | 17,657.68 | 21,990.98 | 19.7% |

The per-start envelope cannot exceed the lower control total, so these savings are upper values up to rounding. CIFAR-100 plain therefore cannot reach 5%, and the count is at most 3. The open issue is whether per-start selection lowers the other references enough to change their result. CIFAR-10 plain has the least room: about 186 ms across 16 starts below its pass line. The rival is that start-to-start control variation is too small to use that margin.

## Secondary first-hit risk

For each solved dense start, hold its recorded binary predictions at the first hit fixed. Compute the exact chance that the one-look and three-look screens would reject it under a fresh uniform order. Sum within each cell. This is the expected number of missed first hits and a union bound on any miss. It needs no independence among starts. Each rate is designed to be at most 1%. Order reuse does not change these marginal rates. A cell with no dense hits would give a vacuous zero. These sums affect neither decision.

## Limits

- The timings, outcomes and totals were seen before this prediction. This is conditional reuse, not fresh statistical evidence.
- Uniform repricing may not describe smaller panels, other batch sizes, synchronization costs or other hardware. Candidate order and cutoff costs stay in its bill.
- Stops and training paths are held fixed. Nothing here shows transfer to new data, tasks or models.
- CIFAR-100 residual rests on only 2 solves in 16 starts.
- Sparse and other screened arms are descriptive. A differing stop leaves their matched cost undefined here.
