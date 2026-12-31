# Can a price forecast identify profitable validation screens?

**The magnitude test failed. The decision rule met its narrow test. The two residual loop comparisons favored screening.** The [design](PROTOCOL.md), [calibration](results/prices.json), [policies](results/policies.json) and [28 predictions](results/predictions.json) were committed [before evaluation](https://github.com/htvarkali/SecondLook/commit/845ff9741f33e97d9c5384d1ef93cf250dc7a6d2). Neither the public counts nor the later schedules were blind. The new evidence consists of synthetic timings on one Apple M1.

[All estimates and intervals](results/summary.txt) · [Machine-readable analysis](results/summary.json) · [Raw files](results/) · [Command order and load](results/log.jsonl) · [Method](dial.py) · [Independent check](verify.py)

## Prespecified tests

| Test | Verdict | Measured evidence |
|---|---|---|
| P1 · direction | Inconclusive | All 49 clear calls agreed, but every one predicted a saving. Seven intervals included zero. Four clear calls in each direction were required. |
| P2 · magnitude | Failed | Slope 1.003 within [0.8, 1.2]. Median absolute error 3.69 percentage points exceeded 3.00 across 56 pairs. |
| P3 · policy choice | Met | The sign rule took 79.96% of full time on the equal-cell average, versus 80.36% for a single look everywhere, 80.88% for image-only selection and 100% for full. |
| L1 · adaptive vs delayed full | Met | Both residual paired intervals for the difference in total time were below zero. |
| L2 · adaptive at the same delayed start | Met | Both residual paired intervals were below zero when the two strategies shared the delay. |

In the frozen code P1 has separate flags for the agreement fraction and whether it is informative. The latter is false, so the agreement fraction cannot establish P1. P3 differs from always using the single look in one cell, the smallest MPS CNN with the plain CIFAR stream. The 0.40-point mean difference comes entirely from that cell. A cautious variant took 80.30% of full. These are arithmetic means of cell time ratios, with no population weighting.

### Whole-loop timings

The six policies use the same 36 archived starts per stream. Values are total seconds over these starts. Hindsight delay begins at the earliest recorded hit within the later stream. Prior delay uses the earlier stream. The combined arm begins at the hindsight delay and applies the adaptive screen. CPU timings are confined to the isolated check comparison.

| Count stream | Full | Single | Adaptive | Hindsight delay | Prior delay | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Plain · noisy CIFAR-100 | 13.51 | 13.20 | 13.11 | 13.35 | 13.50 | 13.07 |
| Plain · Tiny ImageNet | 16.85 | 15.98 | 15.71 | 16.99 | 15.78 | 15.78 |
| Residual · noisy CIFAR-100 | 38.81 | 33.51 | 32.66 | 34.81 | 29.82 | 31.21 |
| Residual · Tiny ImageNet | 53.46 | 44.39 | 42.05 | 45.84 | 41.72 | 38.45 |

For L1, the adaptive arm used 2.15 s less [0.90, 3.45] on residual CIFAR and 3.79 s less [2.32, 5.25] on residual Tiny. For L2 the savings were 3.59 s [2.50, 4.80] and 7.39 s [6.01, 8.84]. Intervals are paired 95% bootstrap ranges over starts. The extra precision in the raw data explains discrepancies when subtracting rounded times.

The prior delay skips an observed first hit on 0, 2, 7 and 3 starts respectively. In these cases it assumes a new hit immediately at the delayed check. Under that favorable assumption its time beats the adaptive arm on both residual streams. The pessimistic sensitivity calculation adds the estimated remaining work to the budget. It cannot recover the missing continuations or an observed cost per success. Hindsight delay is one comparator. It does not optimize over all possible delays.

## Diagnostics and exploratory contrasts

* 4,480 sampled checks included 822 passing draws. There were four false rejections across the three screening arms, affecting two distinct passing draws. Single and image-only each missed one, adaptive missed two. In the 864 whole-loop executions there were zero recorded screening misses. The schedules and images were synthetic replays, so no new accuracy or generalization result follows.
* The [second price measurement](results/prices_drift.json) differed by more than 10% for 43 of 322 chunk means. Ten of the 14 network and output-width settings showed a change above 10% in at least one price including setup and updates. The largest absolute relative change of a chunk mean was 69.8%. No cells were discarded.
* Pricing the realized paths with the original prices splits the error into two parts. Across the 56 pairs, the median absolute difference from changing the paths was 2.36 points. The median absolute difference between priced paths and actual measurements was 1.45 points. The terms include sampling variation and model error. The medians do not add.
* In a post hoc comparison, always using the adaptive screen took 74.76% of full time and was faster than the single screen in 22 of 28 cells. This arm was outside the declared P3 comparator set. The corresponding whole-loop comparison with a single look uses 20,000 paired bootstrap draws per stream. Its intervals are exploratory.

## Reproduce without training or device measurements

Run from the repository root with Python and NumPy. The first command reconstructs the input and policy hashes, exactly counts the risky prefix words, replays sampled decisions and timing comparisons, and checks the published numerical results. The second regenerates the [post hoc contrasts](contrasts.json) separately.

~~~sh
python -B synthesis/dial/verify.py --predictions-sha256 5759216125a520301491d5470e6541f7fe759f3669941e069ff12c4a5cfb1d70
python -B synthesis/dial/contrasts.py
~~~

The [freeze record](FREEZE.md) describes device activity before calibration. The evaluation and replay both passed a second quiet-device check with no thermal or performance warning. The machine remained a shared desktop. Recomputing outcomes from recorded clocks cannot establish repeatability on another device.
