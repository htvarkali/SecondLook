# What survives a stronger comparison?

[Decision record](https://github.com/htvarkali/curvature-research/issues/27) · [Wine protocol](PROTOCOL.md) · [Original study](../diagnostics/README.md) · [Practice manuscript](../diagnostics/manuscript/README.md)

The [earlier result](../diagnostics/results/wave-2/REPORT.md) ruled out a particular promise of savings when everyone pays. It left three scientific questions open.

| Challenge | Evidence and open test |
|---|---|
| Does the rule transfer? | [Wine](transfer/README.md) supplies a new tabular task and 24 disposable calibration curves. Separate refitting from direct use of both image rules. Report poor transfer and weak support. |
| Is curvature useful at matched cost? | [First-order, waiting and randomized controls](comparisons/README.md) on the older development split. The prospective design also locks purchase and wait probabilities from source tuning. |
| What information is necessary for exclusion? | [Proofs and synthetic comparisons](theory/README.md) give a fixed-event impossibility, an interval-specific separation and a second failure case. These are narrow results about the stated support. Priority and practical impact remain open. |

The [initial Claude review](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8211413578) challenged procedure-only transfer, retrospective rate matching and claims of novelty for moment bounds. This revision includes both kinds of transfer, both kinds of rate matching and a head-to-head comparison of the information different tests retain. The earlier image result is never used as fresh evidence.

## Continuing after the manuscript

1. Review design, development freeze and evaluation evidence separately. Record both votes and exact changes on issues [27](https://github.com/htvarkali/curvature-research/issues/27) and [4](https://github.com/htvarkali/curvature-research/issues/4). Use only existing plan allowances, local CPU and available data. The coordinator checks for pauses on issues 4, 18, 24, 26 and 27. One hourly check can take one eligible step. Only main is published.
2. Complete the four cross-reviewed sections and abstract. **An experiment follows the writing stage.** Choose a counterexample, mechanism or sensitivity that could change an interpretation. State a falsifiable contrast, predictions, decision criterion and limitations in [the next question](NEXT.md). A second reviewer checks the exact design before it runs. Commit it first.
3. A fixed, offline [runner](probes.py) computes the approved question and replays it. Keep all outputs under results/probe-N. Both roles inspect the same raw table and report. After agreement, append a conclusion to [the findings](FINDINGS.md) and update the manuscript where warranted. Each question is recoverable from its prior Git revision. Never discard bad results, search repeatedly for significance or classify exploratory probes as fresh confirmation.
4. Both reviewers independently assess the complete project. A substantive, tractable objection triggers another reviewed question. A purely textual objection can trigger a focused revision. There is no fixed research-round count. Stop on two supported readiness decisions or a real blocker. Blockers include missing data or instrumentation, an unresolved correctness dispute or a question that needs new reviewed code outside the supported designs. Stop rather than manufacture a new claim. The public discussion records the reason. Nothing is submitted externally.

### Supported research designs

The [updated plan](../PLAN.md) moves two research probes before manuscript integration. The current question contains a single unindented ASCII control line. N is the next positive integer. Use exactly one space on each side of the pipe.

- **Synthetic challenge.** Format `Probe N | law | hit,cost,success,weight ...`. Use two to eight distinct admissible states and positive integer weights from 1 to 1000. A hit is a multiple of five from 0 to 80, with 85 for a miss. Cost and success must be feasible at some reference limit from 10 to 80 in increments of five. Include a reference success and positive work. The runner computes the exact population ratio and compares the refined paired and axes-only tests on 512 matched multinomial samples of 256 starts. Seed 913051. This measures Monte Carlo behavior for that law only.
- **Incremental curvature.** The first probe used `Probe 1 | directions | 2` with the frozen [impact records](../impact/results/REPORT.md).
- **Validation cost.** The second question uses `Probe 2 | monitoring | 1` after release of the [scheduled validation study](../pace/README.md). Compare the simple schedules with the exact constrained optimum on both tasks. After approval use `python -B -m pace.monitoring run` in the design checkout and `python -B -m pace.monitoring replay` to verify the counts before the next question replaces NEXT.md.
- **Gate sensitivity.** Format `Probe N | budget | B`, for a cap B from 5 to 95 percent of tuning survivors. Hold the fee floor and reject ties at the threshold. Check whether apparent gate benefits persist on the previously released Wine records.
- **Fitting sensitivity.** Format `Probe N | trees | K` for multiples of 16 between 16 and 256 except the 128-tree baseline. Refit and retune using only the published development sample. Changing capacity can move both cutoff and policy. The outcome data are already spent.

The coordinator checks duplicate specifications, including rescaled or reordered laws. Reviewers must reject cosmetic variants. No generated code, arbitrary command or network location is accepted as a design. New instrumented tasks, new costs, real-data replication or new kinds of experiment require a separately reviewed extension.

### Internal review standard

Use the [NeurIPS reviewer criteria](https://neurips.cc/Conferences/2026/ReviewerGuidelines) as a guide. Demand a useful distinction from prior results, a valid proof under explicit assumptions, an independently checked failure case and evidence of why the distinction changes an ML decision. Evaluate relevant controls, adverse cases, uncertainty, resources and reproducibility. Never treat favorable runs or the volume of work as evidence of originality. Transfer claims must match the tested tasks. Practical speedups require elapsed-time validation, and an independent task should challenge any claim of broad usefulness. Controllers cannot predict peer review. This is AI-assisted practice work.

## Offline reproduction

Use [the same dependencies](../extensions/requirements.txt) and run from the project root. The original forest metadata checks the environment. Commands for synthetic and development-only checks follow.

```sh
export PYTHONPATH=extensions:src
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s frontiers -t .
python -B -m frontiers.transfer.experiment
python -B -m frontiers.comparisons
python -B -m frontiers.theory.validate
```

Only after design approval, use `python -B -m frontiers.study develop` in a clean checkout followed by `python -B -m frontiers.study verify`. After the freeze is separately accepted, use `python -B -m frontiers.study evaluate` and then `python -B -m frontiers.study replay`. Replay reads the raw records and rebuilds the fitted rules. It never collects another test cohort. For a reviewed follow-up in its matching Git revision, run `python -B -m frontiers.probes run` then `python -B -m frontiers.probes replay`.
