# A modeled advantage meets the GPU

[Protocol](PROTOCOL.md) · [256 receipts](results/attempts.jsonl) · [Timing report](results/REPORT.md) · [Model comparison](COMPARISON.md) · [Reproduce](README.md)

**The primary test failed.** On the plain network, optimizing rejection and the next prefix together met the practical target on Tiny ImageNet only. The faster mean on both residual tasks is a separate exploratory finding. Comparing just against full validation overstates the evidence for adaptive decisions.

## Elapsed time per verified hit

All starts, including failures, count toward total elapsed time. A positive saving favors joint selection. Ranges are nominal paired 97.5% bootstrap intervals. Both plain tasks had to show at least 5% savings with a positive lower endpoint and matching outcomes. The residual arm was never eligible to rescue that decision.

| Model | Task | Hits per arm | Full late, ms | Joint, ms | Saving [interval] | Joint faster |
|---|---|---:|---:|---:|---:|---:|
| Plain | Noisy CIFAR-100 | 24/24 | 605.34 | 693.26 | −14.52% [−42.00, +2.01] | 8/24 |
| Plain | Tiny ImageNet | 24/24 | 693.45 | 641.67 | +7.47% [+1.45, +12.57] | 16/24 |
| Residual | Noisy CIFAR-100 | 6/8 | 2,002.67 | 1,666.02 | +16.81% [+10.12, +23.00] | 8/8 |
| Residual | Tiny ImageNet | 6/8 | 2,246.68 | 1,951.61 | +13.13% [+9.80, +15.92] | 8/8 |

![Paired savings and uncertainty for plain networks](clock.png)

The [integrity audit](results/analysis.json) checked 6,370,960 matching positions with zero conflicts or missed first hits. Every arm agreed on hits, stops and secondary counts for each start. The two residual failures per task ran through 240 updates. One Tiny residual bootstrap draw had no hits and counted as negative infinity. On plain CIFAR, removing any one four-start block still left negative savings, from −19.83% to −3.79%. On plain Tiny the corresponding range was +4.72% to +9.13%. Keep all runs. There is substantial time variation and no control for shared background drift.

## Which design wins against a cheap alternative?

Only one fixed schedule per mixture component was selected on development for the timed arm. The [2,048 masks](post/roster.csv) were all evaluated in the model. Running every one on hardware would be a different experiment. The selected fixed rule had lower average cost per hit on **both plain tasks** than either adaptive variant. The earlier adaptive rule was 4.91% and 0.58% slower than fixed on CIFAR and Tiny. Joint was 19.16% and 1.27% slower. On the residual architecture joint saved 3.24% and 6.93% relative to fixed, with both intervals spanning zero. Both the two-look control and a fixed order with flexible stopping deserve a direct timed comparison on fresh starts.

## When could an additional wait be worthwhile?

From [analysis.json](results/analysis.json), divide the difference in validation images by the additional scoring reads. This ratio describes the observed workload. It is independent of the price of 250 used for policy fitting.

| Joint relative to full | Images avoided | Extra reads | Images avoided per extra read |
|---|---:|---:|---:|
| Plain CIFAR | 60,912 | 85 | 717 |
| Plain Tiny | 198,464 | 146 | 1,359 |
| Residual CIFAR | 162,864 | 33 | 4,935 |
| Residual Tiny | 190,320 | 67 | 2,841 |

The larger residual ratios motivate a test of validation workload as an explanation. The network, checkpoint distribution and device load all vary, so these four observations cannot identify a cause. For instance, very slow attempts can dominate elapsed time even with identical final weights. Residual runs also came after the plain runs. No causal architecture comparison follows.

**Post hoc latency sensitivity.** If only the 85 extra reads on plain CIFAR could get cheaper, a uniform 33.371057 ms reduction per read would be required to reach the 5% point estimate. This exceeds the [earlier packed synthetic measurement](../late/SPARSE.md) of 2.09 ms per additional decision by roughly 16 times. The workloads differ. Even allowing any constant per-read reduction that keeps every attempt's time positive cannot make the interval pass in this arithmetic exercise. A small improvement in synchronization alone looks unpromising here.

[latency.py](latency.py) subtracts a hypothetical constant times the extra reads per start, holding everything else fixed. With matched hits a resample benefits when its adjusted time is strictly lower and it has at least one hit. The 250th smallest saving is positive if at most 249 draws fail. The script computes the minimum integer nanoseconds from these inequalities and rechecks finite thresholds against the original analysis. No measured file is modified. This calculation is neither a physical cost estimate nor a future performance guarantee. Run after setting the [environment](README.md).

```sh
python -B readcost/latency.py
python -B readcost/clock_plot.py /tmp/paired-clock.png
```

The entire session took 253.133 seconds. Shared loading, warm-up, development and terminal audits are outside time per hit. The fixed panel has low targets, the experiments run on one Apple M1 and a hit indicates passing that panel. We have no evidence of improved optimization, mature accuracy, transfer to new devices or end-to-end savings after offline fitting.
