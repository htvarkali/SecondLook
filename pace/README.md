# How often should a training run pay to check its progress?

[Design](PROTOCOL.md) · [Robust scheduling from first hits](CENSORED.md) · [First-hit protection](THEORY.md) · [Closest prior work](LITERATURE.md) · [Research record](https://github.com/htvarkali/curvature-research/issues/27)

A checkpoint can pass the accuracy target once and fail five updates later. Checking too often costs time. Checking too rarely can lose a whole run. Can we reduce **elapsed time per detected success**, after charging failed starts, without changing how the optimizer trains or materially degrading the result?

## Why change the intervention?

The [original timed comparison](../impact/results/REPORT.md) favored ordinary training on both datasets. In the [incremental replay](../frontiers/results/probe-1/NOTE.md) the gradient-first policy made 104 instead of 124 extra gradient calls on Letter and 18 instead of 24 on ISOLET. It preserved every paid decision. That includes decisions to abandon runs that would have succeeded. [Even a hindsight search](CEILING.md) over time-varying progress thresholds saved at most 4.96% and 11.18% of updates per success on the respective historical samples. This is a bound for a particular rule class in update units, with free decisions.

This experiment changes the cost paid by successful runs as well. It keeps all restarts, charges monitoring on the clock, measures lost and delayed crossings, and tests a cheap fixed schedule against learned and adaptive alternatives.

## The central comparisons

| Question | Evidence that could answer it |
|---|---|
| Can simply changing the learning rate explain an improvement? | Original versus Dense. Both use the same monitoring grid. |
| Can we check less and still detect the first crossing? | Repaired versus Dense at the same rate, under the four [joint criteria](PROTOCOL.md#primary-decision). |
| Is the complex rule necessary? | Tail, End and BestMask against the calibrated schedule. Check for identical interventions before interpreting clock differences. |
| Can censored histories replace complete paths? | Robust uses the worst possible continuation of every skipped first hit. BestMask sees full paths. Compare decisions, costs and disagreements. |
| Is a training statistic worth measuring? | Adaptive pays to inspect the latest minibatches. It must compete with both simple and learned static schedules. |

The two mathematical questions concern **what is identified from a truncated log** and **what protection remains across repeated restarts using one calibrated rule**. The [bounds](CENSORED.md) and [calibration proof](THEORY.md) separate these questions. Neither result establishes an improvement in wall time.

## Historical pilot observations

[96 pilot records](pilot.jsonl), 12 starts per cell. Each entry gives successes out of 12 and milliseconds per success. Failed starts are charged. A dash means no observed success. These values select the rate. They have no confirmatory interpretation.

| Task | 0.0015 | 0.003 | 0.006 | 0.012 |
|---|---:|---:|---:|---:|
| Letter | 0 / — | 8 / 77.34 | 12 / 35.89 | **12 / 28.78** |
| ISOLET | 2 / 445.53 | **9 / 97.89** | 3 / 300.60 | 0 / — |

Validation took about 11% of total pilot time at the selected rates. Even perfect elimination of validation would have limited headroom in this setting. The selected rate for Letter is at the boundary of the four-rate grid. The study cannot identify the best possible optimizer.

## Audit and reproduction

Use the [locked dependencies](../extensions/requirements.txt) and [verified archives](../impact/DATA.md). Run from the project root on CPU. Set IMPACT_DATA to the directory containing the two archives. All research uses local compute. No remote service is needed.

```sh
export PYTHONPATH=.:extensions:src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s pace -t .
python -B pace/ceiling.py . --data "$IMPACT_DATA"
```

The public artifacts are released in two gates. With paths.jsonl and freeze.json available, run `python -B -m pace.study verify`. With the complete release, run `python -B -m pace.study replay`. This checks the freeze, evaluation order and decisions, exact shared counts against full shadow paths, equal-stop secondary scores and regenerated tables. Logged physical time cannot be independently reconstructed from outcomes.

For an independent reproduction, use a clean checkout of the design revision **without** a results directory. Reproductions have their own clocks. The project coordinator requires separate paired approvals before development and timing. Files are exclusive and should never be deleted to force a repeat.

```sh
python -B -m pace.study develop "$IMPACT_DATA"
python -B -m pace.study verify
python -B -m pace.study time "$IMPACT_DATA"
python -B -m pace.study replay
```

## Beyond the first timing result

After release, independently review an exploratory [sensitivity analysis](envelope.py) on the 384 full shadow paths. At each task’s development prices, does Tail or Dense match the exact optimum among all static schedules with at most 5% empirical first-hit disagreement? A strict gap on either task refutes that claim. Explore check prices of 0.05, 0.25, 1, 4 and 16 updates separately. These are modeled prices applied to previously seen paths. Hindsight optima cannot demonstrate a deployable speedup. Keep prior answers in the [findings log](../frontiers/FINDINGS.md).

A strong paper still needs a substantive distinction from earlier work, an independent proof audit, a credible baseline advantage or an informative reason it fails, and evidence beyond these fixed panels. A promising next setting would have expensive validation, transient targets and a larger model. A separate design must freeze tasks, compute caps, a competitive training schedule and a falsifier before new runs. A negative result should narrow the claim. Do not repeat a timed cohort to get a smaller p-value.

Use the [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist) to audit assumptions, compute, reproducibility and limitations. IEEE Transactions on Pattern Analysis and Machine Intelligence is a useful target for the scope of an ML contribution. A journal citation rank cannot establish originality or acceptance prospects. This project is an AI-assisted practice study. No submission is planned.
