# Choosing when to pay for validation

## What the evidence rules out

The [three wider CNN starts](../transferlab/results/REPORT.md) retired a 1,536-image uniform prefix at a 55% target. Keep that gate closed. The [all-target calculation](OPPORTUNITY.md) suggests that the room for improvement depends strongly on the check schedule. The union of realized first-hit times is useful only as a retrospective lower bound on the cost of a common full-check grid. We want to know how close a rule fixed **before a new run** can come to that benchmark.

## Next falsifiable question

Can the times at which prior independent starts first passed determine which full checks can safely be omitted? Treat first hit as a prediction problem with one category per checkpoint plus failure. Measure how many earlier checks a rule can avoid while controlling the probability that the set omits the new first hit. A known candidate must include failure as a distinct outcome and distinguish a guarantee per start from a guarantee conditional on a hit. Compare against full, blindly omitted times at the same risk, frequency ranking with randomized ties and a prior-cost rule. Historical paths support descriptive evaluation through their first hit only. Never extrapolate a later discovery after a miss or convert checks to a live speedup.

A prediction guarantee across exchangeable training starts is different from the uniform-without-replacement guarantee on a single validation panel. A small marginal error across all starts can hide losses on rare hits. Check conditional-on-hit risk first. Any use of the new study's observed answers for design is exploratory. No selection based on repeating one collection.

## Before another live experiment

1. Freeze a data source, a useful operating target chosen independently, a training horizon, a stronger optimized full reference including device-side counting, and a fixed rule derived only from independent calibration. Test the failure and recovery code with synthetic transient hits.
2. Measure both the user cost of missing the first real hit and total wall time per verified hit. Follow every miss to the horizon. Report complete calibration and startup costs, failures, accuracy on a second panel, and the smallest number of future runs that can amortize calibration. Prespecify a practically meaningful margin and paired analysis.
3. Obtain both design verdicts and a separate frozen implementation review before collecting new data. Use only hardware available without paid services. Check at least one additional physical device with a fresh panel before claiming systems transfer. Keep an unresolved limitation if that device is unavailable. Never count CPU and GPU on one computer as two replications.

The [review plan](../PLAN.md) requires adversarial assessment of the mathematical result even if the systems claim fails. Candidate next proof targets are the three-look single-alternative case and the effect of physically constrained prices in the [sequential bound](SPENDING.md). A novel sharp example, a useful impossibility result and a deployable speed advantage are separate contributions.
