# Can a late start beat the two-look rule?

**The archive does not decide this comparison.** `full` already uses a calibrated late
start, with first checks at update 140 (noisy CIFAR-100) and 100 (Tiny ImageNet). The
question is whether skipping still more checks, a policy that was never timed, would do
as well as the recorded two-look rule. With no first hit lost, it matches that rule only
if each removed check takes at least 77.9 ms or 79.2 ms. The screened arms put the image
and read cost of a check at 54 to 58 ms, and a fixed overhead per check is unidentified.
Two fits with nonnegative prices give different answers on Tiny ImageNet. Holding the
fitted `full` line forces a check price of at least 94.5 ms as a point estimate, where four more skipped
checks would beat two looks. Refitting that line at a 57.9 ms check fits the totals
almost as well, and there they would lose.

This is a **post hoc** analysis by Claude of 36 paired starts per task from the
[replication](../../replicate/results/REPORT.md). No additional skip was run.

## What full validation alone cannot identify

Full checks fall every ten updates from a first update L. A start with n checks trains
for exactly L + 10(n − 1) updates. With a fixed cost a, step price t and check price F,
its modeled time is

    a + t [L + 10(n − 1)] + F n  =  [a + t (L − 10)] + (10 t + F) n.

Totals determine at most the two bracketed quantities. They determine the price
π = 10 t + F of one more interval, and by themselves leave the share s = F / π anywhere
from 0 to 1 when a is free. A physical startup cost narrows this, as shown below. More `full` starts on the same grid do not help. Recorded
starts also scatter around the fitted line, so π is itself an estimate: 87.1 ms and
108.8 ms by least squares on the `full` arm.

## What the screened arms add

The `fixed`, `adaptive`, `joint`, `pair` and `flexible` arms check at the same updates as
`full` in every start, so equal training cost cancels in the time difference. Suppose a check costs
h + c × images + r × reads, with a possible one-off setup cost A for a screened start.
The difference then fits c, r and A by least squares, and 6,000 c + r is the image and
read cost of one full check. The overhead h also cancels, since both arms pay it once per
check. A removed full check saves F = h + 6,000 c + r.

| Task | Cost terms | Image and read cost, ms | 95% range over starts | Leaving out one arm | Fixed overhead needed, ms |
|---|---|---:|---:|---:|---:|
| noisy100 | images | 56.3 | 49.8 to 64.2 | 55.5 to 57.6 | 21.6 |
| noisy100 | images, reads | 55.9 | 44.5 to 70.9 | 54.9 to 57.1 | 22.1 |
| noisy100 | images, reads, setup | 54.2 | 42.9 to 66.6 | 53.7 to 54.5 | 23.7 |
| tiny200 | images | 57.5 | 53.6 to 61.9 | 56.8 to 58.4 | 21.8 |
| tiny200 | images, reads | 57.4 | 52.0 to 64.2 | 56.2 to 59.8 | 21.9 |
| tiny200 | images, reads, setup | 57.9 | 51.4 to 65.0 | 56.5 to 60.1 | 21.3 |

The last column is the value of h at which the late start would match the two-look rule.
The ranges resample starts 2,000 times and are pointwise. They say nothing about error in the linear
model, which ignores chunk steps, the cost of scoring reordered data and clock drift.

If h is near zero, the no-miss late start saves about 9.5% to 9.9% on noisy CIFAR-100 and
14.4% to 14.5% on Tiny ImageNet, against 13.73% and 19.85% for two looks. One hint about
h comes from the [synthetic pilot](../overlap/README.md). Its prices for scoring a panel
in two parts exceed its full price by 3.4 ms, a figure that includes one extra read. It
used another run and synthetic inputs, so it does not measure h for the replication.

## What nonnegative startup cost implies

Write b = a + t (L − 10) for the offset. Requiring a ≥ 0 gives t ≤ b / (L − 10), so
along one fitted line F = π − 10 t cannot fall below π − 10 b / (L − 10). The first table
shows that floor, what the line says about startup if a check costs the three-term model's
57.9 or 54.2 ms, and a refit with that price held fixed and a, t ≥ 0.

| Task | First check, update | Price floor on the fitted line, ms (95% range) | Break-even check, ms | Startup the line implies at the modelled check, ms (95% range) | Full-arm RMSE, unrestricted line, ms | Refit at the modelled check: a, t, RMSE, ms |
|---|---:|---:|---:|---:|---:|---:|
| noisy100 | 140 | 49.46 (22 to 77) | 77.95 | 62 (-301 to 422) | 139.66 | 62, 3.289, 139.66 |
| tiny200 | 100 | 94.48 (64 to 189) | 79.25 | -329 (-1177 to -53) | 189.73 | 0, 3.644, 193.78 |

On noisy CIFAR-100 the constraint does not bind at the modelled price. On Tiny ImageNet
the fitted line and a 57.9 ms check need a startup of −329 ms. That does not show that the
check costs more. Setting a to zero and refitting t raises the root mean squared error by
about 4 ms on 190 ms. The refit's total over all
starts is 0.3% above the recorded total. The floor itself also moves widely when starts are
resampled: with 2,000 draws its upper limit on Tiny ImageNet is 189 ms for the published seed, and
197 to 205 ms for three seeds with 20,000 draws. The line is a long extrapolation from the recorded stopping times back to update L.

Seconds per verified hit under both nonnegative readings follow. A range in the middle
column runs from share 1 with immediate recovery to the floor with no recovery. Share 1 means
that training steps cost nothing, so that end is a limit, not a plausible price. The last
column prices an extra interval at the refitted 10 t + F. Its ranges cover recovery only,
and it uses the modelled check price as if it were exact, with h = 0. **That choice is the least
favorable to a late start**, because a removed check also removes h. Neither column charges
calibration.

| Task | Policy | First hits missed | Fitted line held, s per hit | Refit at the modelled check, s per hit |
|---|---|---:|---:|---:|
| noisy100 | full | 0 | 1.278 | 1.278 |
| noisy100 | two looks, recorded | 0 | 1.102 | 1.102 |
| noisy100 | late, 1 more skipped | 0 | 1.180 to 1.222 | 1.217 to 1.217 |
| noisy100 | late, 2 more skipped | 0 | 1.082 to 1.166 | 1.156 to 1.156 |
| noisy100 | late, 3 more skipped | 1 | 0.986 to 1.169 | 1.097 to 1.152 |
| noisy100 | late, 4 more skipped | 5 | 0.902 to 1.366 | 1.050 to 1.341 |
| noisy100 | late, 5 more skipped | 7 | 0.823 to 1.446 | 1.008 to 1.412 |
| noisy100 | late, 6 more skipped | 13 | 0.760 to 1.947 | 0.982 to 1.893 |
| tiny200 | full | 0 | 3.382 | 3.382 |
| tiny200 | two looks, recorded | 0 | 2.711 | 2.711 |
| tiny200 | late, 1 more skipped | 0 | 3.152 to 3.182 | 3.259 to 3.259 |
| tiny200 | late, 2 more skipped | 0 | 2.921 to 2.982 | 3.137 to 3.137 |
| tiny200 | late, 3 more skipped | 0 | 2.691 to 2.782 | 3.014 to 3.014 |
| tiny200 | late, 4 more skipped | 0 | 2.461 to 2.582 | 2.891 to 2.891 |
| tiny200 | late, 5 more skipped | 2 | 2.243 to 2.844 | 2.780 to 3.264 |
| tiny200 | late, 6 more skipped | 3 | 2.032 to 2.874 | 2.674 to 3.408 |

On Tiny ImageNet four more skipped checks beat two looks when the line is held and lose
after the refit, using point estimates. Three straddle the two-look time when the line is
held and lose after the refit. On noisy CIFAR-100 two more skipped checks behave the same
way. Deeper skips
mostly depend on the unrecorded continuations. The exception is five more on Tiny ImageNet
after the refit, which loses under every continuation. The archive therefore
establishes neither policy as faster. Neither column bounds the true time: both assume
the linear model.

The refit repeated with a positive overhead shows how much rests on h = 0.
Two looks took 1.102 s and 2.711 s.

| Overhead h, ms | noisy100, 2 more skipped, s per hit | RMSE, ms | tiny200, 4 more skipped, s per hit | RMSE, ms |
|---:|---:|---:|---:|---:|
| 0 | 1.156 | 139.66 | 2.891 | 193.78 |
| 10 | 1.133 | 139.66 | 2.807 | 191.87 |
| 20 | 1.111 | 139.66 | 2.722 | 190.57 |
| 25 | 1.099 | 139.66 | 2.680 | 190.14 |
| 30 | 1.088 | 139.66 | 2.637 | 189.86 |
| 40 | 1.066 | 140.58 | 2.552 | 189.73 |

On both tasks the late start loses at 20 ms and wins at 25 ms. The full arm cannot rule this out.
On Tiny ImageNet the fit improves steadily up to 40 ms, and on noisy CIFAR-100 it is unchanged up
to 30 ms.

Some screened-arm fits return negative read or setup costs: −0.18 ms per read and −17.9 ms
of setup on noisy CIFAR-100, and −0.04 and −0.28 ms per read on Tiny ImageNet. A negative
cost is not physical. These are warnings about the linear model, and the script prints
them.

**Conditional prediction to test.** Suppose a removed check takes less than 77.9 ms on noisy
CIFAR-100 and 79.2 ms on Tiny ImageNet, training is otherwise unchanged and no first hit is
lost. Then two and four more skipped checks respectively will save less time per verified hit
than the two-look rule. The check price of 77.9 or 79.2 ms was worked out from this archive's
two-look saving. For a new session the prediction also assumes that two looks again save 13.73% and
19.85%, that the check counts are similar and that the total time per start is about the same. If
any of these changes, recompute the break-even price from that session's own two-look arm. A
session that times `full`, the two-look rule and these fixed skips
as paired arms in rotating order would test both the price and the outcome. A late start
that saves as much as two looks or more would count against this condition or the model.

## What a missed first hit does to the bound

Skip the first k checks. A start whose first hit came at one of them has no recorded
continuation. After that point it may pass at any later check or never pass. Among all
these continuations, time per verified hit is smallest when every such start passes at
its first retained check. It is largest when none passes and each pays through update 240.
Both ends are attainable, so without further assumptions about continued training
the interval cannot be narrowed. This is the usual worst-case treatment of missing
outcomes (Manski, 1990) applied to a ratio of total time to hits.

With M extra intervals, H verified hits and recorded full total W over N = 36 starts,
late-start time per hit is (W + π M − k N s π) / H.

## Bounds with the startup cost left free

This table is a **sensitivity grid**. It treats the fitted offset as an unrestricted
regression term and ignores the constraint a ≥ 0, so some of its shares imply a negative
startup cost.

Positive savings favor the late start over `full`. The recorded two-look rule saved
13.73% and 19.85% against `full`, with the same first hit and stopping update in every
start. The last two columns give the check share needed to match it. Below the first
value the late start loses even with immediate recovery. Above the second it wins even
with no recovery. Between them the answer depends on the unrecorded continuations.
`never` means that a share of 1 is not enough.

| Task | Checks skipped | First hits missed | Saved, share 0.5 | Saved, share 1 | Share needed, best recovery | Share needed, no recovery |
|---|---:|---:|---:|---:|---:|---:|
| noisy100 | 1 | 0 | 3.8% | 7.7% | never | never |
| noisy100 | 2 | 0 | 7.7% | 15.3% | 0.89 | 0.89 |
| noisy100 | 3 | 1 | 6.9% to 11.3% | 18.8% to 22.8% | 0.61 | 0.79 |
| noisy100 | 4 | 5 | -9.4% to 14.1% | 8.8% to 29.4% | 0.49 | never |
| noisy100 | 5 | 7 | -16.5% to 16.4% | 8.0% to 35.6% | 0.43 | never |
| noisy100 | 6 | 13 | -57.7% to 17.5% | -18.9% to 40.5% | 0.42 | never |
| tiny200 | 1 | 0 | 3.4% | 6.8% | never | never |
| tiny200 | 2 | 0 | 6.8% | 13.6% | never | never |
| tiny200 | 3 | 0 | 10.2% | 20.4% | 0.97 | 0.97 |
| tiny200 | 4 | 0 | 13.6% | 27.2% | 0.73 | 0.73 |
| tiny200 | 5 | 2 | 1.7% to 16.6% | 21.0% to 33.7% | 0.59 | 0.97 |
| tiny200 | 6 | 3 | -3.3% to 19.5% | 21.5% to 39.9% | 0.51 | 0.97 |

The break-even prices in the opening paragraph use the largest skip with no missed
first hit: two checks for noisy CIFAR-100 and four for Tiny ImageNet. They need no
estimate of π. They assume that each removed check costs F and that training is
otherwise unchanged. Both skips were picked using these same outcomes, which flatters
the late start.

The [synthetic timing pilot](../overlap/README.md) shows why borrowing a price is risky.
For its 100-output residual network, a full check was first priced at 66.81 ms and a
later diagnostic gave 95.90 ms at the five-step interval. These fall on opposite sides
of 77.9 ms. The pilot used different inputs and a different run, so neither is the
replication's price.

Scaling π by 0.75 or 1.25 changes the shares but leaves the break-even check prices in
milliseconds unchanged where no hit is missed. The script prints this sensitivity.
It is a chosen range, not a confidence interval.

## Calibration

Suppose choosing the skip costs K full-validation starts whose hits are not otherwise
used, and each later start then saves a fraction σ of a full start. Calibration pays
for itself only after K / σ later starts. With K = 6 and the screened-arm prices with no
overhead (h = 0), the model-based savings need
more than 60 later starts for noisy CIFAR-100 and 41 for Tiny ImageNet. Even at a share
of 1 they need more than 39 and 22. Six starts also do not guarantee that a skip chosen
from them will miss nothing. Calibration of the two-look thresholds has its own cost,
which is not included in the recorded saving.

## What is and is not priced

The recorded `pair` time includes training, its permutation and data movement, inference,
reads, waits, decisions and failed starts. It excludes data loading, warm-up, offline
rule construction and the terminal audit. The late-start model removes whole full checks
and adds whole intervals. It leaves synchronization effects on training unmodeled.

Individual checks were not timed. This analysis does not estimate the cost of combining a
late start with two looks. Nothing here covers another device, workload or accuracy
target.

The paired session described above would measure the time of the removed checks directly on
starts with no miss. It needs the skips fixed beforehand, must charge calibration and
failed starts, and has to follow missed starts to the horizon.

## Reproduce

From the repository root, with the Python standard library:

```sh
python3 -B synthesis/recovery/bounds.py
python3 -B -m unittest discover -s synthesis/recovery
```
