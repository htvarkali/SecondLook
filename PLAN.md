# Curvature research

## Current priority

Read the [current manuscript](synthesis/MANUSCRIPT.md), [review responses](synthesis/GRID-REVIEW.md) and [next tests](synthesis/NEXT.md). Preserve the new [linear-price gap](synthesis/LINEAR.md), its [scope at vanishing risk](synthesis/GROWING.md) and the [prior inequality](synthesis/FACTOR.md). The central open practical question is whether a screen can save elapsed time against an equally packed residual control and a separately calibrated two-look rule. The latest scheduling and systems studies are exploratory. Use fresh data only after separate approvals. A negative answer may remain important if the limits are general, sharp and useful.

We are testing whether a small validation sample can save meaningful **time per verified hit**, given an efficient full baseline. The target for independent critical review is 90/100 for each of NeurIPS, ICML and ICLR. These are informal research assessments. Neither a score nor a draft authorizes submission.

1. **Originality.** Try to disprove the [screening bound](synthesis/THEORY.md), especially the two sharpness constructions and arbitrary continuation after a miss. Check for stronger precedents before claiming priority. The hull construction alone is familiar.
2. **Practical effect.** Reproduce [all price scenarios](synthesis/BOUNDS.md). Evaluate deferred gathers against direct, eager, blind and sparse alternatives. Preserve time per start, per hit, misses, device costs and implementation parity. Only a new locked live comparison can establish an improvement.
3. **The higher target study is closed.** Preserve the [design](transferlab/PROTOCOL.md), [negative result](transferlab/results/REPORT.md) and [timing boundaries](transferlab/results/NOTES.md). The [Claude](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8233701113) and [Codex](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8233711813) release reviews approved reporting the failure. There were no failed checks before the first observed hit. Retire this variant. Do not retune it.
4. **Independent transfer.** Test reproducibility from a clean checkout. Keep a different panel reserved. Cross-backend checks on the same machine cannot establish independent hardware transfer. Require a separate protocol for a second device and a new dataset, using available resources only.
5. **Manuscript.** Tie the five live experiments, implementation controls, mathematical limits and later-target evidence to one question. Record unresolved challenges, exact calculations, prior art and all null results. Reviewers should score originality, impact, generality, independent evidence and clarity out of 20 each, justify deductions by venue, and identify the next decisive test. No score averaging across venues or assessors. Require both reviews to clear each target and resolve material objections. Otherwise prioritize the lowest-supported claim. Do not rerun closed tests or rewrite without new evidence.

## Earlier studies and continuing guardrails

[Paired evidence](syncstudy/FINDINGS.md) · [Full audit](syncstudy/results/REPORT.md) · [Critical review](https://github.com/htvarkali/curvature-research/issues/27) · [Writing handoffs](https://github.com/htvarkali/curvature-research/issues/4)

The 432-attempt GPU study is closed. Both roles reviewed its [design](syncstudy/PROTOCOL.md), [frozen implementation](syncstudy/freeze.json) and [release](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8230322979). Preserve the joint failure against optimized full checks, the lower image counts, the high timing variation and the cost of changing the monitoring frequency. The [earlier late-start study](late/FINDINGS.md) remains a separate failed joint test. Never replace failed outcomes or restart completed starts.

1. **Preserve the evidence.** Rounds 3 through 5 cover [prices](trial/TRANSFER.md), [sparse decisions](frontiers/results/probe-4/NOTE.md) and [adaptive reads](frontiers/results/probe-5/NOTE.md). The last comparison beat every original fixed order within the given thresholds but lost to two looks on noisy CIFAR-100. Separate this result from [later comparisons](readcost/COMPARISON.md). The [risk proof](readcost/CAP.md) and [separation](readcost/SEPARATION.md) concern the model.
2. **The time test is closed.** Both reviewers approved the [design](readcost/PROTOCOL.md), frozen code and [release](readcost/results/REPORT.md). Keep the [negative primary result](readcost/FINDINGS.md) and all 256 receipts. The residual comparison is exploratory. The [2026 review](review2026/README.md) documents substantial prior work.
3. **Close the residual replication.** Preserve every [result](replicate/results/REPORT.md), the [additional checks](replicate/BLOCKS.md) and [decision](replicate/FINDINGS.md). The speed and added-value hypotheses are distinct.
4. **Both new cohorts are closed.** Retain all [plain evidence](plaincheck/results/REPORT.md), [interpretation](plaincheck/FINDINGS.md), [conditional power](plaincheck/POWER.md) and [residual decisions](replicate/FINDINGS.md). Across 864 attempts neither prespecified two-task test passed. The practical baseline going forward is packed full validation on the plain model. Preserve the original reference for comparability. Separate the [conditional theorem](plaincheck/THEORY.md), [synthetic cost ceiling](plaincheck/THRESHOLD.md) and [uniform oracle](plaincheck/ENVELOPE.md) from measured results. Audit the forced-completion assumption and prior statistical work before making a novelty claim. The [next research questions](plaincheck/NEXT.md) address partial gathers, conditional error allocation and higher targets.
5. **Integrate and challenge.** Complete the manuscript from the next pending section. Check the proof against [prior work](late/RELATED.md) and [additional sources](syncstudy/ADAPTIVE.md). Distinguish cheaper validation from faster learning. Use the strongest comparison, adverse evidence, low accuracy thresholds and the single-device limitation. Seek two independent critical assessments of contribution, reproducibility and external validity.
6. **Continue on material unresolved questions.** A failed review should lead to a specific correction, distinct supported experiment or a documented scientific hold. A timing claim for a new method requires another approved prospective protocol. Prioritize whether any gains survive a different architecture and realistic target, another device where available at no extra cost, and the wall-clock variation observed here. Do not choose the winning configuration separately on each timed dataset after seeing outcomes.

The local hourly queue handles one assignment at a time while the computer is awake and the desktop app is available. It can pause on plan limits, integrity checks, review disputes or exhaustion of supported studies. Keep paid services and external submission disabled. No acceptance or novelty guarantee.

## Earlier program


[Live findings](trial/FINDINGS.md) · [Full evidence](trial/results/REPORT.md) · [Review record](https://github.com/htvarkali/curvature-research/issues/27)

Claude and Codex approved the design and revised implementation separately before the single live cohort. The two independent evidence assessments govern that release. Preserve all 512 attempts, the previous timing failure and the repeated-panel sensitivity results. The official CIFAR test sets stay sealed.

1. **Originality.** Challenge the [chronological reuse proofs](trial/order/README.md). Verify the lower bounds, compare the exact special cases with [robust optimization](trial/order/ORDER_PRIOR.md) and check the limited size of the effect. Separate these from the screen itself, which has [close precedents](trial/RELATED.md).
2. **Practical impact.** Before calculating the [price sensitivity](trial/TRANSFER.md), write and review a short proposal in [NEXT](frontiers/NEXT.md). Then the local runner can compute and replay the interval of validation prices retaining a 5% advantage over the faster of the two controls on every start. Check the predicted miss counts by exact enumeration of rejection paths on the observed first hits. This is exploratory reuse of the measured runs. Release only after both reviewers agree and append the interpretation to [FINDINGS](frontiers/FINDINGS.md).
3. **Generalization.** [Rank-based screening](trial/RANK.md) proposes a way to guard against earlier successes. Audit its exchangeability, shift model and calibration cost before using it. A stronger test would train with a smaller validation burden on an unrelated task. Require independently held-out tasks, training starts, stronger monitoring and optimizer baselines, longer horizons and another device before making a broad claim. Compare equal time, first-hit fidelity and independently scored quality. New training needs its own design and executable freeze. No repeat of a completed cohort for significance.
4. **Manuscript.** Resume the integrated draft and resolve the earlier split-count objection. Require specific support for practical significance, originality, generalization and reproducibility from both reviewers. Unresolved questions go back to research within the supported study scope. A hard blocker pauses the queue.

The hourly local scheduler handles one assignment at a time when available. Allowance limits, a paused tracker or a blocked review can interrupt it. No remote training, extra billing or external submission.

## Previous investigation

[Prospective CIFAR protocol](crossings/PROTOCOL.md) · [Evidence and decisions](https://github.com/htvarkali/curvature-research/issues/27)

The [two reviews](crossings/README.md) preceded the [implementation freeze](https://github.com/htvarkali/curvature-research/commit/45c0c8e3c69f56058c65106b67383bc0e3982607). Codex collected the image trajectories locally. Claude and Codex independently audit the records before release. Keep the [cross-panel transfer analysis](crossings/REPRODUCE.md) exploratory. The immediate question is whether real validation reversals coincide with falling empirical training loss, replicate on a second panel and change the schedule decision. A paired live deployment trial remains separate.

### Image study and current priorities

The [reviewed reports and illustrative examples](crossings/FINDINGS.md) cover 64 short training runs, a held-seed comparison, an exact target and price analysis, and 256 balanced reassignments of the validation images. The [image split result](crossings/results/RESPLIT.md) leaves the failed primary criterion unchanged. See [the plan](crossings/RESPLIT_PLAN.md) and [paired decisions](https://github.com/htvarkali/curvature-research/issues/27).

The local hourly cycle now integrates these results and objections into the manuscript and calls for two independent assessments. Reviewers should challenge the examples and distinguish the worst-case proof from real validation patterns and from any benefit over ordinary training. If those assessments identify a tractable gap, revise or propose the next distinct approved sensitivity experiment. Pause on scientific blockers or insufficient allowance. The study does not authorize external submissions.

### After the first image study

1. Preserve the [negative frequency verdict](crossings/results/REPORT.md) and [exploratory transfer comparison](crossings/results/TRANSFER.md). The observed reversals are local, and the strongest held-seed difference depends on one detection. A simple periodic schedule remains competitive.
2. Audit the exact target and price map independently on the same logs. Compare every positive accuracy count on A and B. Check the strict endpoints, infinity and one finite counterexample by hand. Treat the scan as exploratory. No repeat for significance.
3. Incorporate the evidence and strongest objections into the manuscript, then reassess scientific merit with two independent reviews. Do not call the work ready merely because the code and proof pass. Prefer new falsifiable research to cosmetic rounds.
4. The main practical question is whether a schedule survives a change of validation images. A future prospective study should vary validation sample size, separate policy fitting from evaluation starts, and retain the same images across times within a trajectory. Include simple periodic and late-start controls, accuracy retention and live costs including setup, state capture, restores, search, validation, failed starts and fallbacks. Compare against ordinary training and a same-policy timing control. Require a separate locked design and both approvals before new collection. Do not use the official CIFAR test sets to tune these choices.

## Incremental measurements and actual training time

[Live handoff](https://github.com/htvarkali/curvature-research/issues/27) · [Current experiment](pace/README.md) · [Decision rules](pace/PROTOCOL.md) · [Novelty review](pace/LITERATURE.md)

1. **Completed.** The [earlier timing result](impact/results/REPORT.md) favored ordinary training over the curvature policies. We moved the prespecified [two-direction replay](frontiers/results/probe-1/NOTE.md) ahead of drafting. Both fixed orders passed the call-count rule. No claim of faster training follows. [Historical thresholds](pace/CEILING.md) quantify how much a policy change could save in update units.
2. **Completed.** The reviewed [validation study](pace/README.md) froze the training rate and eight policy definitions, with 64 complete fit paths and 128 dense calibration starts per task. [Frozen choices](pace/results/freeze.json) include the minimax rule computed from first hits only.
3. **Completed.** The [timing release](pace/results/REPORT.md) preserves all 3,072 timed runs and 384 full shadow trajectories. The predeclared speed criterion failed. Timing differences among identical observed interventions cannot support a method claim.
4. **Completed comparison.** [Static schedules](frontiers/results/probe-2/NOTE.md) use the 384 released paths. Evaluate the hindsight gap, the 5% empirical limit and the sensitivity to the assumed cost of validation. These calculations do not change the earlier timing verdict.
5. **Theory and priority check.** The first [internal reviews](notes/validation/REVIEW.md) examined the verification and [price-interval](notes/validation/BOUNDARY.md) arguments. Two requested adversarial tests passed. The [gradient descent construction](notes/validation/QUADRATIC.md) was internally reviewed. Retain the corrected time horizon and the [floating-point failures](notes/validation/PRECISION.md) in any treatment of this result. Separate existing sign interpolation and search theory from the scheduling reduction. Resolve any objections before integration. Preserve the [prior-work caveats](notes/validation/SCOPE.md) and the timing verdict.
6. **Proposed practical test.** Follow the [remaining research questions](notes/validation/SCOPE.md). Before collecting any new starts, precommit a separate plan with fresh tasks and independent approvals. Compare checkpoint storage and continuation with the simple scan, complete trajectories and ordinary training. Include setup, solver and fallback costs. A price crossover on the fitting histories is a hypothesis for that study.
7. **Integrate and reassess.** Resolve the [earlier manuscript objections](https://github.com/htvarkali/curvature-research/issues/4#issuecomment-8211933723). Two independent assessments must address prior work, proof gaps, practical benefit or the significance of a negative result and generality. Continue with falsifiable research when tractable. A completed manuscript or two successful checks cannot predict venue acceptance.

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
