# Can simple validation schedules attain the constrained minimum?

Probe 2 | monitoring | 1

This preregisters the [monitoring follow-up](../pace/README.md#beyond-the-first-timing-result) before manuscript integration. The comparison has not been run for this proposal. Independent review and publication of the design precede computation.

## Released evidence and prediction

The [original four-part test](../pace/PROTOCOL.md#primary-decision) of Repaired against Dense failed on both tasks. The [released counts](../pace/results/summary.csv) and [Tail versus Dense contrasts](../pace/results/REPORT.md) show why fewer checks alone cannot settle the new question. Each row covers 192 paired starts. Paired columns give Dense first and Tail second.

| Task | Hits | Updates | Checks | Tail misses | Tail delays |
|---|---:|---:|---:|---:|---:|
| Letter | 192 / 192 | 8390 / 8400 | 1870 / 720 | 0 | 1 |
| ISOLET | 123 / 122 | 14085 / 14160 | 3009 / 1104 | 1 | 2 |

I predict that on **each task** at least one of Tail and Dense attains the exact minimum modeled cost per hit under the disagreement cap. The winner may differ by task. Tail removes many early checks with few changed detections. A rival explanation is that first hits also cluster unevenly *within* the suffix. A mask with gaps could skip rarely useful checks and save more than the extra updates and lost hits cost.

## Fixed comparison

Use only the 384 complete [shadow paths](../pace/results/shadow.jsonl) at the [protocol](../pace/PROTOCOL.md) rates. Keep the [development lock](../pace/results/freeze.json) unchanged. The primary price p in updates per check is the exact check_ns / update_ns ratio from 64 fit paths per task.

| Task | Learning rate | Tail checks | p |
|---|---:|---|---:|
| Letter | 0.012 | 0 and every 5 from 35 through 80 | 285984 / 512712 |
| ISOLET | 0.003 | 0 and every 5 from 55 through 80 | 1249646 / 2264614 |

Follow [the enumeration](../pace/envelope.py) over all 32,768 static masks. Check at 0 and, if still running, 80. The 15 optional checks run from 5 to 75 in steps of 5. Dense includes all of them. Stop at the first observed target hit. Minimize (total updates + p × total visited checks) / detected hits, charging failures through 80.

Count each Dense first hit detected later or missed entirely as one disagreement. Require 20 × disagreements ≤ Dense hits, allowing at most 9 of 192 on Letter and 6 of 123 on ISOLET. Report misses and delays separately.

## Decision and scope

- A feasible simple schedule must tie the constrained minimum by exact rational comparison. The smallest mask only breaks display ties. Frontier membership alone is insufficient.
- A strict gap for every feasible simple schedule on either task refutes the prediction, even if only Dense is feasible. No pooling. A zero-hit mask has undefined cost and cannot qualify. With no Dense hits the task is undefined and cannot support a pass. Report any defined refutation separately.
- Repeat the comparison at 0.05, 0.25, 1, 4 and 16 updates per check for sensitivity only. Keep all frozen schedules fixed. Report every price, including infeasibility and constrained regret where defined. No grid result can change the primary verdict.

The [offline runner](../pace/monitoring.py) must verify the release and freeze before analysis and reproduce both probe files byte for byte on replay. Hold on verification failure. No new starts, timing runs or tuning.

This exploratory comparison is conditional on previously viewed outcomes, fixed panels, rates and prices. Searching and scoring on the same paths measures hindsight headroom only. A gap may reflect sample variation. The empirical cap gives no future guarantee, ignores delay length and imposes no secondary accuracy constraint. Adaptive rules lie outside the search. Neither outcome establishes a deployable policy or an elapsed-time gain.
