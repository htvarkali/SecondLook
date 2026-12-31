# How much screening remains after a late start?

**The timing forecast failed.** In a synthetic pilot on one Apple M1, 10 of 12 comparisons
missed the two-percentage-point tolerance. Three predicted the wrong direction. In all
14 conditions, including both full baselines, the mean measured time across six blocks
exceeded the forecast by 7.28% to 25.85%. A later diagnostic found large shifts in
component times. The pilot cannot separate those shifts from errors in the cost model.

A separate calculation shows why even accurate component prices would leave an ambiguity. A late start
can remove exactly the failures that screening would have processed cheaply.

## What the pilot measured

Claude timed a residual network with 100 outputs on synthetic 32 × 32 RGB inputs. Each trial
ran ten groups of either 5 or 40 AdamW steps with batches of 64. At a full check the device
scored 6,000 examples in chunks of up to 512 and read the result once. A screen reordered
the panel once per trial, scored 2,560 examples and read the result. It scored the remaining
3,440 and read again unless the script specified an early exit. Training and scoring ran on
the device. The script determined the exits independently of accuracy.

The [declaration](PREREG.md) records the criteria within the same session. The
[forecast](predicted.csv) used [component prices](prices.json) in milliseconds.
The step price used the median of five 40-step runs divided by 40. Segment prices used
five repetitions and the reorder price used seven. The file contains just the five prices
used here and the model and software identifiers.

Each [timing block](timed.csv) contains all seven policies at both intervals in randomized
order. The baseline `full` checked all ten times. The four `screen` policies rejected 0, 3,
6 or 9 of the first nine checks. The final check always completed. The remaining two policies
skipped three checks, then either completed every check (`late3`) or rejected three of the
remaining failures (`late3screen3`). No trial skipped training steps.

For each of the twelve nonbaseline conditions, the replay compares the recorded forecast
with 100 times one minus the ratio of summed durations to summed `full` durations at that
interval, using all six blocks. The sign failures were `screen0` at both intervals and
`screen3` at 40 steps. The predicted ordering of `screen3` and `late3` held at both
intervals. These outcomes leave the forecast unsuitable for a speed claim.

## How stable were the prices?

The six paired blocks varied sharply. For example, with 40 steps and nine exits,
screening against full validation ranged from a 41.51% slowdown to a 25.66% saving.
The replay reports the minimum and maximum for each policy against the full check
in the same block and at the same interval.

After the failed forecast, Claude ran a [separate diagnostic](phases.csv) with extra
device synchronization around each stage. Within each interval, the step statistic
is the median of 42 per-trial mean step times. The full-check statistic is the median
of 12 per-trial means from the two unscreened policies.

| Component | Original price | Diagnostic at 5 steps | Diagnostic at 40 steps |
|---|---:|---:|---:|
| Training step | 3.88 ms | 7.80 ms | 11.79 ms |
| Full check | 66.81 ms | 95.90 ms | 81.39 ms |

The one-minute system load average after each diagnostic trial ranged from 4.37 to
16.18. Its source is unknown. This extra synchronization changes the workload, and
the diagnostic measured a different run. It cannot reconstruct the original prices
or establish what caused their variation. A future test should measure prices inside
the training loop and declare a drift threshold and abort rule before timing.

## What changes when we preserve the same failures?

This **post hoc** analysis by Codex uses late full checks as the baseline. The pilot
placed three exits at the midpoints of three equal bins of eligible failures, rounding
the zero-based positions down. With all nine failures eligible, it rejected at 1, 4 and 7.
After skipping 0 through 2, the script redistributed the exits to 4, 6 and 8. Preserving
the original decisions would instead leave only 4 and 7. The pilot never timed that case.

Let f failures precede one compulsory completed check. Suppose screening would reject
r of these failures, and a late start skips the first k failures. The number m of
retained rejections satisfies

    max(0, r − k) ≤ m ≤ min(r, f − k).

Every integer in this range is attainable. Place r − m rejections among the skipped
failures and m among the retained ones. The two inequalities give exactly the two
capacity constraints.

Assume unchanged training work, additive costs, setup A, full check F, prefix P and
suffix S. A rejection saves S relative to completing both stages. The difference in
milliseconds between a full late schedule and its screened version is

    saving = m S − [(f − k + 1)(P + S − F) + A].

For positive S the count bounds give sharp bounds on the modeled saving. Here f = 9,
k = r = 3. The overhead is 28.309 ms, and each retained rejection saves 39.799 ms.
One retained rejection suffices to cover that overhead. Zero are possible. The model
alone therefore cannot identify the sign from the total number of rejections.

| Steps per check | Possible modeled savings | Redistributed model | Preserved model | Measured redistributed | Faster blocks | Omit one block |
|---|---:|---:|---:|---:|---:|---:|
| 5 | −4.28% to 13.76% | 13.76% | 7.75% | 16.14% | 6/6 | 14.41% to 17.57% |
| 40 | −1.40% to 4.51% | 4.51% | 2.54% | 2.53% | 4/6 | −2.32% to 6.06% |

The model divides by ten groups of training steps plus seven full checks. The measured
comparison divides the total time saved by the total `late3` duration. The last column
gives sensitivity to omitting each paired block in turn. It is not a confidence interval.
The apparent match between 2.54% and 2.53% concerns different workloads. Even the 16.14% saving with six faster blocks occurred in a pilot whose component
prices failed to transfer. The separate diagnostic measured 7.80 ms per step at that
interval, about twice the original 3.88 ms. The model range assumes constant prices
and does not bound observed times under drift.

These data cannot establish a gain on real training. A prospective comparison would
need shared starts, checkpoint-specific validation orders fixed before skipping, equally
optimized controls, and time per verified hit including calibration, recovery and failed
attempts. The simple count argument assumes no missed success.

## Reproduce the audit

Run from the repository root using the Python standard library. No training or downloads
are needed. This package reproduces the arithmetic, ranges and diagnostic summaries
from recorded rows. It omits the device timing and component pricing scripts. It
cannot regenerate the underlying measurements.

```sh
python3 -B synthesis/overlap/replay.py
python3 -B -m unittest discover -s synthesis/overlap
```

The replay checks all 14 forecast entries against component prices and reads all 84
durations, plus 84 separate diagnostic rows. Tests check normalized input hashes, malformed tables, the reported contrasts
and all rejection placements through nine failures, including the 84 possible choices
of three among nine. The CSV rows preserve the archived values in their original order
with normalized line endings. The hashes identify the replay inputs, without independently
establishing when the forecasts were written.
