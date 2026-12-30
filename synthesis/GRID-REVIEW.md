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
