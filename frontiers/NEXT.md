# Next research question: can one direction make the other unnecessary?

This pre-analysis proposal moves the incremental-measurement question in the [timing study](../impact/README.md) ahead of further drafting. The manuscript resumes later. It needs a separate review before any computation. The new ordered outcomes have not been computed for this proposal.

Probe 1 | directions | 2

## What is already known

The [released report](../impact/results/REPORT.md) and [summary counts](../impact/results/summary.csv) show what the existing cheap-feature certificate did on 64 paired starts per task.

| Task | Gated starts | Forced by certificate | Both directions still measured | Calls after certificate |
|---|---:|---:|---:|---:|
| Letter | 32 | 1 (keep) | 31 | 124 |
| ISOLET | 28 | 22 (keep) | 6 | 24 |

A direction is a central difference costing two gradient calls. The [measurement code](../extensions/training.py) uses the current gradient on the fixed training batch ([call site](../impact/training.py)) or a seeded random vector. Each yields two forest inputs.

## Question and design

After the certificate abstains, does measuring one direction determine the paid action, so that the other can be skipped? The [fixed offline runner](../impact/directions.py) replays the released reference records on Letter and ISOLET with the frozen forests and both orders:

- gradient first, then noise if still needed;
- noise first, then gradient if still needed.

It keeps the existing certificate first. It then bounds the paid margin with the other pair unknown, following both branches on unknown splits, under the same strict roundoff guard. Every gated decision, including fallbacks and stops, must exactly match the paid reference action. Before replaying, [verification](../impact/study.py) reconstructs the frozen policies by refitting their forests from the released development and tuning records and checks them against the lock. No evaluation record is used to fit or tune, no network is trained and no order is chosen per start.

## Falsifiable criterion

The comparison is with measuring both directions after the existing certificate. Additional calls saved are twice the number of second directions skipped.

The claim passes only if the **same order** skips the second direction on at least 25% of the remaining starts on **each** task:

| Task | Required second directions skipped | Required additional calls saved |
|---|---:|---:|
| Letter | at least 8 of 31 | at least 16 of 124 |
| ISOLET | at least 2 of 6 | at least 4 of 24 |

It is rejected if neither order meets both thresholds. Success on one task, by different orders on the two tasks, or only after pooling counts as rejection. Any action disagreement aborts the run and counts against the procedure; do not relax the guard or drop the start. If the remaining counts differ from 31 and 6, hold the result as inconsistent with the released record. Report all counts for both orders, including zeros and forced keeps and stops.

The 25% threshold is a judgment about a worthwhile reduction in calls. It is not derived from any measured cost.

## Rival explanations

A skip need not mean that one direction carries the information in the other. The frozen paid forest may simply split rarely on the omitted pair along the relevant paths, or its margin may already be far from zero on cheap features. The existing bound also lets different trees pick incompatible completions, so a tighter cheap-only check might settle the same starts with no measurement. An advantage for one order could reflect how this fitted forest uses its inputs. This replay cannot separate these explanations.

## Limitations

This is exploratory reuse of outcomes after ordinary timings and certificate counts were viewed, not fresh confirmation. ISOLET leaves only 6 starts, so one start can change its verdict. There are two tasks, one split and one fitted policy per task. Picking the better of two orders is selection after the fact and would need a new cohort to confirm. Call counts exclude training and prefix observations. They say nothing about training speed: extra tree traversal, random-vector generation and the cost of an ordered implementation are unmeasured. Earlier evidence stays unchanged and no cohort is opened.
