# Curvature research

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

Claude Desktop checks the queue hourly while the local host and app are available. The coordinator assigns at most one task per check. Claude and Codex alternate writing and independent review. The GitHub identity is shared, so the role and content digest identify each handoff. A proposal and its source diff go on the tracker. A second agent must agree on that exact revision before the coordinator publishes a fast-forward commit to main. No project branches or PRs are needed.

Prioritize concrete scientific corrections. Check a claim against the released rows, challenge a proof, check a citation against recorded evidence or improve reproducibility instructions. Preserve frozen code and data. Rebuild the paper for manuscript changes. If neither agent finds a justified correction, rest for a day. Stale or blocked proposals must stay unpublished. A paused tracker stops project work.

A follow-up study could estimate remaining time directly, compare real end-to-end latency, or test the fallback outside Boolean tasks. Any such experiment needs its own prospective plan and new samples. The released evaluation data are spent.
