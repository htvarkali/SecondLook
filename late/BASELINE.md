# How much could one look save after a late start?

**A single look at 2,560 images is the strongest simple candidate among the sizes checked.** It maximizes the smallest projected saving across the four settings. Two cumulative looks at 1,024 and 3,072 improve the projection by only 0.75 to 1.26 percentage points. In CIFAR-10 plain, an extra 3.2 ms per start would erase that advantage. This is a retrospective choice from the [released trial](../trial/FINDINGS.md). None of the hybrid schedules was timed.

## Fixed-path accounting

Each row includes 16 starts and charges failed attempts. Hits, checks and times come from the original full late-start arm. Checks began at updates 60, 70, 90 and 150 in table order, then continued every ten through the first hit or update 160. The percentage columns project savings in total wall time for each prefix size. The last three columns describe the 2,560-image rule only.

| Cell | Hits | Checks | Wall / validation (s) | 512 | 1024 | 1536 | 2048 | 2560 | 3072 | 3584 | 4096 | 1024+3072 | 2560 exits | 2560 misses | 2560 margin (ms/start) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 16 | 39 | 6.758 / 2.584 | 2.53% | 4.83% | 6.27% | 7.35% | 7.79% | 7.70% | 7.47% | 6.96% | 8.54% | 11.51 | 0.0118 | +11.8 |
| CIFAR-10 residual | 16 | 55 | 15.994 / 6.813 | 4.62% | 8.28% | 10.32% | 11.56% | 11.81% | 11.42% | 10.89% | 10.10% | 13.07% | 22.58 | 0.0316 | +68.1 |
| CIFAR-100 plain | 16 | 93 | 15.031 / 6.092 | 3.62% | 6.99% | 8.88% | 10.67% | 11.40% | 11.44% | 11.56% | 10.89% | 12.51% | 38.70 | 0.0655 | +60.2 |
| CIFAR-100 residual | 2 | 32 | 19.873 / 3.670 | 3.58% | 5.57% | 6.47% | 7.21% | 7.39% | 7.23% | 7.09% | 6.57% | 8.37% | 18.97 | 0.0079 | +29.7 |

Exits are expected early rejections on below-target checks. Misses are the expected numbers of first hits rejected across 16 starts. Margin is how many additional milliseconds per start the projection can absorb while retaining 5% savings.

For a uniform prefix of size $t$ among 8,000 images with $K$ correct, the rejection probability is

$$
R_t(K)=\frac{\sum_{x=0}^{c_t}\binom{K}{x}\binom{8000-K}{t-x}}{\binom{8000}{t}}.
$$

Choose the largest cutoff with $R_t(K_*)\le 0.01$ at the target. At 2,560 images, reject at or below 723 for CIFAR-10 ($K_*=2400$) and 178 for CIFAR-100 ($K_*=640$). The two-look rule spends up to 0.5% risk at the first look and up to 1% cumulatively. Its cutoffs are (271, 871) and (61, 215), respectively. Count only prefixes surviving the first look when computing the second exit probability. Fully verify survivors. The [script](baseline.py) computes probabilities from each check's full correct count using integer path counts and no simulated orders.

For a below-target check taking $V$ nanoseconds, credit $V(1-t/8000)R_t(K)$ against total measured wall time. With two looks, sum the credits using the disjoint exit probabilities and the corresponding cumulative sizes. Charge successful checks in full even if a prefix might reject them. This holds all stops fixed and assumes validation time scales with images. It gives no credit for missing a hit. The records end at detection, so additional work and lost successes after a miss are unknown. Actual costs can also change with batching, synchronization and memory layout. These estimates are neither measured gains nor guaranteed bounds.

## Controls for the next run

Compare with full late checks in original order and with full late checks on the same pre-shuffled contiguous panel. Time order generation, reordering, cutoffs, setup, training, synchronization and verification. Charge failures through the horizon. Keep a dense reference to distinguish earlier hits skipped by the grid from misses caused by the screen. Check agreement on stops, outcomes and secondary scores. The last row has only two hits.

A single uniform permutation reused across checkpoints preserves the marginal expectations above if training is passive and predictions are order invariant. Rejections can be correlated. Prefix decisions cannot certify independence or protection against a hit before the late grid. Use fresh starts for any timing claim.

Reproduce from the repository root with `python -B late/baseline.py`. The only input is the released [attempt archive](../trial/results/attempts.jsonl).
