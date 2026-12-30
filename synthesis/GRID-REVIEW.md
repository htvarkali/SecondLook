# What changed after the first paired manuscript review?

Both [Claude](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8233818426) and an [independent Codex reviewer](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8233839258) recommended revision of [the first synthesis](https://github.com/htvarkali/curvature-research/commit/1870f5137923ff7b8aa4daa5886c2d28a421dcd4). Their judgments concern that revision. Neither is a decision by a venue.

| Objection | Revision | Remaining limitation |
|---|---|---|
| The upper factor resembles earlier results. | [Reduction](FACTOR.md) to a bounded prophet inequality. The finite-population question is whether the extremal profile can occur under one valid rule. | No claim of establishing historical priority. |
| Flexible prices may drive the extremum. | [Uniform gap for linear prices](LINEAR.md), a two-look witness and [11,502 finite checks](LINEAR_CHECK.md). The [vanishing-risk analysis](GROWING.md) concerns a different order of limits. | No explicit positive gap for a practical fixed risk across all panel sizes. |
| All-target maxima lack their hit counts. | [Both sets of witnesses](OPPORTUNITY.md) now report targets and hits. The original maxima have one hit in three. | Three shared-panel starts only. |
| The residual baseline could be faster. | The [synthetic factorial test](CONTROL.md) found a benefit in every matched block for packed full validation with a wide batch relative to native 512. | No new end-to-end residual trial. Historical estimates stand unchanged. |
| Screening may save work but worsen cost per hit. | [Shared-randomness argument](GRID.md), [schedule optimizer](COUPLED.md), and [cross-study replay](SCHEDULE.md) now charge later scheduled work after a missed first hit. | Post hoc counts and synthetic costs cannot establish deployment gains. |
| Independent transfer is weak. | [CPU and integrated GPU comparison](BACKEND.md) found different magnitudes for the same validation batch change. | The two backends share the same M1. The second physical system and independent run remain outstanding. |

### A falsification standard

A selective-venue case needs a test of the new theory on practically constrained costs, an external attempt to falsify the bounds, or an end-to-end incremental improvement over strong controls. New formal claims remain provisional pending independent scrutiny. The study cannot infer acceptance from an internal score.

### Second paired review

On the [revised paper](https://github.com/htvarkali/curvature-research/commit/7c24a0e4dce2cbdd2f5d490306d108c1b58a2d43), both [Claude](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8234029725) and [Codex](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8234039751) asked for the distinction between fixed and vanishing risk in the main text. It now appears alongside the fixed-risk theorem, with the stronger single-look comparator and panel-size quantifiers stated explicitly. The PDF includes the four full technical appendices.

The [numerical certificate](GRID_BOUND.md) addresses the 1% risk question on the two observed grids of possible lengths. A separate direct calculation checked 100,098 inequalities across 332 grid and target combinations. The 2.48199 ceiling for three looks concerns saved images on failing checks relative to the best single look. The hardware comparison and the unrestricted quantitative gap remain open. The [next five independent assignments](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8234040762) concern originality, cost, generality, replication and the paper's main conclusion.
