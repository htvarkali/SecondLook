# What did reducing GPU waits buy?

[Predeclared design](PROTOCOL.md) · [Released report](results/REPORT.md) · [Machine-readable results](results/analysis.json) · [Replay instructions](README.md) · [Additional block analysis](BLOCKS.md)

**The two-dataset test failed.** On noisy CIFAR-100 the optimized full late check had the lowest mean time of the strategies, averaging its two identical implementations. On downsampled Tiny ImageNet the conditional screen had the lowest mean. Both primary intervals include zero. The most defensible engineering change is to give the full control the cheaper scoring path. The evidence does not justify routinely turning on the screen.

![Savings with uncertainty for both tasks](timing.png)

## Live comparison

Each entry is deployment milliseconds per verified hit, including time spent on unsuccessful starts. The optimized reference averages two independent timings of the same algorithm on each seed. Positive savings indicate less time.

| Task | Original late | Optimized late | Conditional screen | Savings vs optimized, nominal 97.5% interval | Savings vs original, nominal 97.5% interval |
|---|---:|---:|---:|---:|---:|
| Noisy CIFAR-100 | 706.12 | 641.28 | 651.86 | −1.65% [−11.18, 6.73] | 7.68% [−0.75, 15.15] |
| Tiny ImageNet at 32 × 32 | 890.74 | 817.21 | 746.98 | 8.59% [−2.04, 17.49] | 16.14% [7.53, 25.51] |

* **Fair control.** Faster full validation alone reduced the observed means by 9.18% and 8.25% versus the original. The second estimate has an interval spanning zero. Fusing classification and invalid-value detection halves the number of explicit scoring transfers on full checks. The code also removes intermediate training barriers. This bundled change does not identify the contribution of any one optimization.
* **Fidelity.** All four principal arms agreed on every stopping step, success flag and secondary count. Each succeeded on 36/36 noisy starts and 35/36 Tiny starts. No screen rejected a first hit. Across 10,896,384 overlapping correctness positions there were zero conflicts. Repeated positions count separately. This audit cannot establish invariance for unobserved predictions. Halving the check frequency delayed 14 and 17 shared hits, respectively, and lost one additional Tiny hit. That arm had slightly higher secondary accuracy on common hits.
* **Uncertainty.** Against the optimized average, the screen won 18/36 and 26/36 paired timings. A positive lower bound and at least 5% mean savings were required on each task. Only the secondary comparison against the original implementation on Tiny passed its task-level criteria. The differences versus the one-prefix screen were just 1.29% and 1.22%, with wide intervals. Adding the historical calibration cost to each arm changed the primary savings to −1.08% and 5.89%. This excludes the incremental search cost.
* **Time variation.** Removing each of the [six time blocks](BLOCKS.md) in turn leaves noisy estimates from −5.32% to +2.02% and Tiny estimates from +5.72% to +10.21%. This exploratory check mixes changes in workload and device state. It does not rescue the failed decision. The primary intervals use 20,000 paired resamples and exclude common device drift and panel variability.

## Where the savings went

| Task | Exit at 2,560 | Exit at 4,096 | Finish via bypass | Finish through both prefixes | Images avoided | Explicit scoring reads, full → screen |
|---|---:|---:|---:|---:|---:|---:|
| Noisy CIFAR-100 | 18 | 19 | 49 | 24 | 98,096 (14.86%) | 110 → 226 |
| Tiny ImageNet | 69 | 26 | 96 | 29 | 286,864 (21.73%) | 220 → 400 |

The screen omitted about 846 images per extra scoring read on noisy CIFAR-100, compared with 1,594 on Tiny. These ratios describe the headroom for savings if costs were linear. Each full validation still needs a final result. A first-prefix rejection replaces that read, whereas a completed three-stage check adds two waits. The conditional bypass avoided 49 and 96 intermediate reads respectively, compared with checking at 4,096 on every path surviving 2,560. An unconditional second check might also reject more cases.

The [scoring-only benchmark](baseline.txt) on resident synthetic logits reduced median latency for 6,000 rows from 0.792 to 0.329 ms at 100 outputs and from 1.079 to 0.360 ms at 200 outputs. That excludes network inference. Read counts are explicit transfers in source code, not profiler measurements of stall duration.

## Additional synthetic experiment

After closing the timed comparison we [profiled](waits.py) each possible route using randomly initialized CNNs on synthetic images. [All 384 observations](waits.jsonl) use the fused kernel and the same batch sizes, order-balanced over 24 rounds per width. Immediate reads block after each stage. The counterfactual defers all reads until the last stage has been dispatched. Both run the same stages and transfer the same correctness vectors. All corresponding bits matched in the checks. A real screen needs the earlier answers to choose the route, so the deferred column cannot be deployed as measured. Timing includes host dispatch and device completion.

| Classes | Route | Immediate ms | Deferred ms | Difference ms | Median paired difference ms |
|---:|---|---:|---:|---:|---:|
| 100 | full | 52.737 | — | — | — |
| 100 | early | 23.379 | — | — | — |
| 100 | middle | 37.840 | 39.845 | -2.005 | +0.373 |
| 100 | bypass | 54.822 | 53.475 | +1.347 | +1.327 |
| 100 | through | 57.944 | 56.317 | +1.628 | +1.793 |
| 200 | full | 52.595 | — | — | — |
| 200 | early | 23.535 | — | — | — |
| 200 | middle | 39.492 | 37.223 | +2.269 | +2.344 |
| 200 | bypass | 53.450 | 52.792 | +0.658 | -0.059 |
| 200 | through | 56.612 | 52.753 | +3.859 | +1.842 |

Early and middle end at 2,560 and 4,096 respectively. Bypass and through both finish at 6,000. Through visits both intermediate boundaries. Full makes one decision. The first three numerical columns report means and their difference. The varying signs and discrepancies with paired medians argue against treating every extra host read as a fixed millisecond tax.

## Next question and scope

[Probe 5](ADAPTIVE.md) asks whether the observed count should determine the next prefix length, including the option to finish immediately. The [two-boundary argument](WINDOW.md) handles a penalty for missing a real hit. The comparison searches all fixed subsets of the same eleven batch boundaries. It prices extra transfers relative to a full check, tests sensitivity to that price, and reuses observations for modeling only. If the best adaptive policy merely learns to avoid screening, that would be informative too.

Before any new timing claim, freeze a policy without selecting it on these 72 starts, use the optimized control and independent starts, and plan for the observed variation in runtime. Check a second architecture and a setting with realistic target accuracy. These experiments used one Apple M1, short runs of a small CNN, a fixed 6,000-image training-split panel and low targets of 8.10% and 1.95%. They do not establish faster learning, competitive final accuracy or a speedup across accelerators.

## Reproducibility and review

Internal reviews covered the design ([Claude](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8229989663), [Codex](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8229952401)), [frozen executable](https://github.com/htvarkali/curvature-research/commit/e184f454fa80b3ade053134af4f3edc7ad0072ad) ([Claude](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8230090973), [Codex](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8230048148)) and [released evidence](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8230322979). The block analysis, forced-route profile and next proposal were separate additions. They were outside that evidence vote.

Use the environment in [README.md](README.md) from the repository root. The profile summary uses the stored times. Repeating the synthetic profiler on Apple MPS requires a fresh file and the additional flag `--measure`.

```sh
python -B syncstudy/figure.py timing.png
python -B syncstudy/blocks.py > blocks.md
cmp blocks.md syncstudy/BLOCKS.md
python -B syncstudy/waits.py syncstudy/waits.jsonl
```
