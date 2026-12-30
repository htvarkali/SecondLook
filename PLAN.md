# Curvature research

## Incremental measurements and actual training time

[Live handoff](https://github.com/htvarkali/curvature-research/issues/27) · [Current experiment](pace/README.md) · [Decision rules](pace/PROTOCOL.md) · [Novelty review](pace/LITERATURE.md)

1. **Completed.** The [earlier timing result](impact/results/REPORT.md) favored ordinary training over the curvature policies. We moved the prespecified [two-direction replay](frontiers/results/probe-1/NOTE.md) ahead of drafting. Both fixed orders passed the call-count rule. No claim of faster training follows. [Historical thresholds](pace/CEILING.md) quantify how much a policy change could save in update units.
2. **Review the validation study.** Compare a [minimax schedule](pace/CENSORED.md) from truncated logs with a complete-path optimizer, a calibrated repair, an adaptive measurement and ordinary baselines. Agree on design before any new paths. Freeze all choices by independent review after 64 fitting paths and 128 calibration starts per task.
3. **Time and audit.** Measure 192 new paired starts per task under eight policies, then replay against complete shadow paths. Publish adverse outcomes. Report rates, delay, failures, secondary quality, setup amortization and the precise baseline responsible for any advantage.
4. **Challenge a stronger claim.** After releasing measurements, agree on the [monitoring sensitivity question](pace/README.md#beyond-the-first-timing-result) and check it against the evidence on both tasks. Keep retrospective comparisons separate from prospective timing.
5. **Integrate and reassess.** Resolve the [earlier manuscript objections](https://github.com/htvarkali/curvature-research/issues/4#issuecomment-8211933723). Two independent assessments must address prior work, proof gaps, practical benefit or the significance of a negative result and generality. Continue with falsifiable research when tractable. A completed manuscript or two successful checks cannot predict venue acceptance.

The hourly coordinator uses the local Mac and existing subscription allowances. No submission, paid services or repeated tests for significance.

## Earlier transfer and theory work

[Three challenges](frontiers/README.md) · [Protocol](frontiers/PROTOCOL.md) · [Live decisions](https://github.com/htvarkali/curvature-research/issues/27)

The paired image study has been released. Its testing authority has ended. The [released study](frontiers/results/wine/REPORT.md) compares a refit against two transfers on Wine, contrasts first-order probes with curvature, tests random purchase and waiting controls and studies which event counts can detect infeasibility. No prior test may be repeated for significance. The research queue continues after the integrated manuscript through prereviewed questions, executable sensitivity studies, paired audits and additional proof work within the published scope.

## Paired study on the cost of information

[Full plan](diagnostics/README.md) · [Review and decisions](https://github.com/htvarkali/curvature-research/issues/26) · [Exact protocol](diagnostics/PROTOCOL.md) · [Working manuscript](diagnostics/manuscript/README.md)

The five investigations cover statistical feasibility with an uncertain baseline, timing, paying versus training, selective measurement and external transfer. The pre-evaluation design and fitted rules require two reviews of one revision. The plan authorizes only the fixed wave-2 evaluation after both approvals. Keep prior evidence immutable and treat its reuse as exploratory. Report disappointing comparisons, gaps in the public logs and limits of the cost model. This is a practice study with no submission step.

## Earlier follow-up on image classifiers

[Five-extension plan](extensions/PLAN.md) · [Live checkpoint](https://github.com/htvarkali/curvature-research/issues/18) · [Scientific review](https://github.com/htvarkali/curvature-research/issues/24)

The follow-up studies larger networks, optimizers, measured GPU costs, randomized fallback and prediction of remaining work. The original study below stays frozen. Study-scale experiments require a reviewed protocol. Held-out scoring requires a second review of the exact fitted rules. Engineering pilots use their own seed family.

## Original release

[Manuscript](paper/main.pdf) · [Results](results/study/README.md) · [Live tracker](https://github.com/htvarkali/curvature-research/issues/4)

The first study asks whether adding a priced Hessian at step 100 lowers work per solution compared with both a tuned timeout and a same-time first-order predictor. This is a practice project. No submission is planned.

| Milestone | Evidence |
|---|---|
| Pilot and design | [Screen](results/task1_failure_rates.csv), [steering](notes/curvature/RESEARCH.md) and [protocol](notes/experiment-plan.md) |
| Independent protocol review | [#6](https://github.com/htvarkali/curvature-research/issues/6) at 396f4c6 |
| Development and independent policy review | [#8](https://github.com/htvarkali/curvature-research/issues/8) at dbcb21b |
| Evaluation and accounting | [Released records](results/study) at 8359530, [independent replay](src/replay.py) and [history](notes/deviations.md) |
| Paper and final review | [Sources](paper), [literature](notes/literature.md), [numerics](notes/numerics.md) and [release audit](https://github.com/htvarkali/curvature-research/issues/15) |

## Continuing collaboration

Claude Desktop triggers one local queue hourly when available. Bounded local experiment jobs and independent reviews take priority over corrections to the original manuscript. All work stays on main. Reviewed changes publish by fast-forward after agreement on the same content. The live tracker in issue 4 controls pauses. Work uses the existing subscriptions and this machine only. See the [workflow and quality criteria](extensions/PLAN.md) for the review requirements and limits.
