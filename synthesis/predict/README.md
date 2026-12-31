# When does a screen save time?

**From one earlier session on the same network and code, the rule called the sign of all ten
residual contrasts correctly and abstained on all six plain ones.** It met the
[criteria written before the forecasts](DECLARED.md). The support is thin. The ten calls come
from one session and two tasks, and always saying "saves" gets those ten right too. The rule was
given the images, reads and checks of the target session. With counts from the earlier session instead,
the 95% range missed the recorded saving in all three Tiny ImageNet cells we could test.

This is an **archived replay** by Claude in time order. The outcomes were already published and
known when the rule was written, so nothing here is a prospective test.

## The rule

Compare a screen with `full`, which scores all 6,000 images from the same late start. If both stop
at the same updates, training and any fixed cost per check cancel. Per start, the screen saves

    c U − r R − A,

where U is the number of images it does not score, R its extra reads, c the price of an image, r
the price of a read and A the one-off setup. In this linear model a screen saves time when

    U > A / c + (r / c) R.

Failed checks supply U. A start that passes at its first check supplies none and still pays A.

1. **Say `saves` or `loses`** only if a 95% range from an earlier session, covering prices and
   run-to-run noise, lies on one side of zero.
2. **Abstain** if the range contains zero, or if the network, batching or ordering code changed.
3. **Abstain against a still later start** unless the time of a removed check has been measured
   and the outcome of missed hits is known. See the last section.

At the prices of the earlier residual session, two looks in the replication cleared the
requirement easily. These are point estimates.

| Task | Setup, in images | One extra read, in images | Images avoided per start, two looks | Extra reads per start | Images needed per start |
|---|---:|---:|---:|---:|---:|
| noisy100 | 1,522 | 426 | 16,258 | 4.03 | 3,239 |
| tiny200 | 1,725 | 994 | 33,113 | 6.00 | 7,691 |

## Forecasts against the archive

The first two groups are in domain. In the last two the network or code changed, so the rule
abstains and the range shows what abstaining withheld. `From prices` and `From noise` give each
part alone. Noise comes from the identical `fast` and `twin` arms of the
[synchronization study](../../syncstudy/FINDINGS.md).

| Target | Task | Screen | Forecast, % | 95% range | From prices | From noise | Call | Recorded, % | In range |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| readcost, plain | noisy100 | fixed | -3.8 | -14.3 to 5.0 | -11.7 to 0.6 | -7.3 to 7.4 | abstain | 3.89 | yes |
| readcost, plain | noisy100 | adaptive | -2.8 | -12.4 to 6.2 | -9.4 to 1.8 | -7.3 to 7.4 | abstain | -0.82 | yes |
| readcost, plain | noisy100 | joint | -2.6 | -12.0 to 6.5 | -8.9 to 2.2 | -7.3 to 7.4 | abstain | -14.52 | no |
| readcost, plain | tiny200 | fixed | 6.9 | -16.8 to 15.6 | -16.4 to 13.5 | -5.9 to 6.1 | abstain | 8.63 | yes |
| readcost, plain | tiny200 | adaptive | 9.5 | -8.5 to 18.2 | -7.8 to 16.2 | -5.9 to 6.1 | abstain | 8.10 | yes |
| readcost, plain | tiny200 | joint | 9.3 | -4.8 to 17.8 | -3.6 to 15.6 | -5.9 to 6.1 | abstain | 7.47 | yes |
| replicate, residual | noisy100 | fixed | 11.0 | 4.5 to 17.1 | 8.4 to 13.2 | -5.8 to 5.8 | saves | 11.55 | yes |
| replicate, residual | noisy100 | adaptive | 13.3 | 7.0 to 19.7 | 11.0 to 15.6 | -5.8 to 5.8 | saves | 15.01 | yes |
| replicate, residual | noisy100 | joint | 14.3 | 7.8 to 20.7 | 11.6 to 16.9 | -5.8 to 5.8 | saves | 15.13 | yes |
| replicate, residual | noisy100 | pair | 13.5 | 7.0 to 19.8 | 10.8 to 16.1 | -5.8 to 5.8 | saves | 13.73 | yes |
| replicate, residual | noisy100 | flexible | 13.0 | 6.6 to 19.4 | 10.8 to 15.3 | -5.8 to 5.8 | saves | 12.38 | yes |
| replicate, residual | tiny200 | fixed | 14.9 | 9.0 to 24.0 | 11.6 to 22.4 | -4.7 to 4.7 | saves | 18.45 | yes |
| replicate, residual | tiny200 | adaptive | 16.3 | 10.4 to 26.3 | 12.7 to 25.4 | -4.7 to 4.7 | saves | 21.76 | yes |
| replicate, residual | tiny200 | joint | 19.1 | 10.9 to 31.5 | 13.6 to 30.1 | -4.7 to 4.7 | saves | 21.78 | yes |
| replicate, residual | tiny200 | pair | 19.5 | 10.4 to 32.4 | 13.0 to 31.3 | -4.7 to 4.7 | saves | 19.85 | yes |
| replicate, residual | tiny200 | flexible | 16.7 | 9.8 to 27.2 | 12.6 to 25.5 | -4.7 to 4.7 | saves | 20.15 | yes |
| readcost, residual | noisy100 | fixed | 21.2 | -3.3 to 43.1 | -1.5 to 39.8 | -12.3 to 12.0 | abstain (domain) | 14.02 | yes |
| readcost, residual | noisy100 | adaptive | 26.2 | -2.5 to 51.4 | -1.3 to 48.7 | -12.3 to 12.0 | abstain (domain) | 14.11 | yes |
| readcost, residual | noisy100 | joint | 26.6 | -2.0 to 52.5 | -0.9 to 49.7 | -12.3 to 12.0 | abstain (domain) | 16.81 | yes |
| readcost, residual | tiny200 | fixed | 18.5 | 0.4 to 31.1 | 3.2 to 27.5 | -9.7 to 10.1 | abstain (domain) | 6.66 | yes |
| readcost, residual | tiny200 | adaptive | 20.0 | 0.4 to 33.0 | 2.8 to 29.7 | -9.7 to 10.1 | abstain (domain) | 7.61 | yes |
| readcost, residual | tiny200 | joint | 20.6 | 5.8 to 34.8 | 9.4 to 31.4 | -9.7 to 10.1 | abstain (domain) | 13.13 | yes |
| plaincheck, plain | noisy100 | fixed | -4.1 | -13.4 to 3.4 | -11.2 to 0.8 | -5.9 to 5.9 | abstain (domain) | -1.33 | yes |
| plaincheck, plain | noisy100 | fresh | -4.3 | -12.4 to 3.9 | -10.1 to 1.3 | -5.9 to 5.9 | abstain (domain) | -0.74 | yes |
| plaincheck, plain | noisy100 | history | -3.7 | -11.8 to 4.4 | -9.6 to 2.1 | -5.9 to 5.9 | abstain (domain) | 0.11 | yes |
| plaincheck, plain | tiny200 | fixed | 4.6 | -23.3 to 12.7 | -23.3 to 11.2 | -4.8 to 5.0 | abstain (domain) | 2.52 | yes |
| plaincheck, plain | tiny200 | fresh | 6.3 | -1.7 to 13.3 | 0.1 to 11.4 | -4.8 to 5.0 | abstain (domain) | 0.56 | yes |
| plaincheck, plain | tiny200 | history | 6.8 | -1.0 to 14.1 | 0.9 to 12.2 | -4.8 to 5.0 | abstain (domain) | -0.22 | yes |

- **Declared criteria.** Ten in-domain cells were decided, none with the wrong sign. The range
  missed one of six plain cells, the most allowed, and none of ten residual cells. Three other
  random seeds gave the same calls and counts.
- **Dependence.** Arms in a session share the reference runs, so these are not 16 separate tests.
  The number of new sessions with a decided call is one.
- **Abstention.** Of the six plain cells, four recorded a saving and two a loss. `Always saves`
  would have been wrong twice.
- **Prices are regression coefficients.** The plain noisy CIFAR-100 fit puts a full panel at
  107.2 ms, above the 95.2 ms it gives for a whole interval that also includes ten updates. That
  is not physical. Setup, read and image prices are hard to separate with two screened arms.

## What the forecast needed to know (post hoc)

The rule read the target session's check counts, which a user would not have. For the three arms
timed in both residual sessions, this table draws the counts from the earlier eight starts instead.

| Task | Screen | Earlier session, % | Forecast with earlier counts, % | 95% range | Recorded, % |
|---|---|---:|---:|---:|---:|
| noisy100 | fixed | 14.02 | 12.8 | 6.4 to 19.5 | 11.55 |
| noisy100 | adaptive | 14.11 | 15.7 | 9.2 to 22.8 | 15.01 |
| noisy100 | joint | 16.81 | 16.4 | 9.7 to 23.6 | 15.13 |
| tiny200 | fixed | 6.66 | 7.5 | -0.1 to 15.2 | 18.45 |
| tiny200 | adaptive | 7.61 | 7.8 | 0.4 to 15.9 | 21.76 |
| tiny200 | joint | 13.13 | 12.1 | 5.2 to 20.3 | 21.78 |

The three Tiny ImageNet ranges all fall short of the recorded saving. The replication had
more failed checks per start, 13.0 against 10.5. The sign was still right where the
range excluded zero, and the `fixed` cell would have been an abstention. **Counts, not only
prices, limit the forecast.** Simply repeating the earlier saving fails on Tiny ImageNet in the
same way.

## Why the earlier forecasts failed

**Joint screening on plain noisy CIFAR-100.** The [adaptive study](../../readcost/PROTOCOL.md)
expected a smaller, possibly negative, saving there and recorded −14.52%. The rule would have
abstained, but its range, −12.0% to 6.5%, does not reach the outcome. Neither the price range nor
the noise range alone does either. The declared explanation therefore fails for this cell.

A post hoc look finds one start, seed 481014, where the screen took 2,026 ms and `full` took 633 ms
with the same stop. Without that pair the loss is 5.16%. The relative gap, 1.05, is about twice
the largest gap between identical arms, 0.54. The receipts do not say what slowed that run. The
recorded result stands, and a noise model built from 36 twin pairs understates rare slow runs.

**The synthetic pilot.** It [missed a two-point tolerance](../overlap/README.md) in 10 of 12
comparisons. The table gives a 95% t interval for the mean of six paired block savings.

| Steps per check | Policy | Forecast, % | Recorded, % | Mean block saving, % | 95% half-width | Missed by over 2 | Forecast in block interval |
|---:|---|---:|---:|---:|---:|---|---|
| 5 | screen0 | -4.48 | 8.66 | 7.92 | 8.13 | yes | no |
| 5 | screen3 | 9.37 | 12.61 | 12.00 | 14.72 | yes | yes |
| 5 | screen6 | 23.22 | 32.37 | 31.87 | 6.38 | yes | no |
| 5 | screen9 | 37.07 | 44.94 | 44.38 | 5.68 | yes | no |
| 5 | late3 | 23.24 | 29.01 | 28.35 | 8.31 | yes | yes |
| 5 | late3screen3 | 33.81 | 40.47 | 39.83 | 7.15 | yes | yes |
| 40 | screen0 | -1.74 | 2.11 | 1.40 | 10.76 | yes | yes |
| 40 | screen3 | 3.64 | -7.27 | -7.08 | 15.58 | yes | yes |
| 40 | screen6 | 9.01 | 10.85 | 10.26 | 10.48 | no | yes |
| 40 | screen9 | 14.39 | 8.30 | 7.02 | 25.41 | yes | yes |
| 40 | late3 | 9.02 | 7.43 | 6.58 | 15.78 | no | yes |
| 40 | late3screen3 | 13.12 | 9.77 | 9.70 | 4.46 | yes | yes |

In all 12 conditions the half-width exceeds two points, so six blocks could not have confirmed the
forecast at that tolerance. In seven of the ten misses the forecast lies inside the block interval.
Those misses do not show that the cost model is wrong. The other three do not fit this
explanation: with five steps per check, `screen0`, `screen6` and `screen9` all saved more than
forecast by more than the block scatter allows. The intervals are pointwise and treat the blocks
as independent, which drift can break.

## Against an optimized late start

`full` here is already a late start. A stronger rival starts later still. Taking its start from the
earliest hit in the earlier residual session drops five more checks on noisy CIFAR-100 and six on
Tiny ImageNet. In the replication that would have missed 7 of 32 and 3 of 17 first hits. The runs
stopped at those hits, so what would have followed is unrecorded.

The [recovery bounds](../recovery/README.md) then give 0.823 to 1.446 s per hit against 1.102 s for
two looks on noisy CIFAR-100, and 2.032 to 2.874 s against 2.711 s on Tiny ImageNet. Refitting with
nonnegative prices gives ranges that also contain the two-look time. **The rule abstains on both
tasks.** The good calls above are against `full`, not against this rival.

## Next

A test needs a new session with its own approval: `full`, two looks and a fixed later start as
paired arms, with misses followed to the horizon, a twin arm for noise, and the forecast, including
its check counts, frozen first. Nothing here covers a second device or higher accuracy targets.

## Reproduce

From the repository root, with the Python standard library:

```sh
python3 -B synthesis/predict/forecast.py
python3 -B -m unittest discover -s synthesis/predict
```
