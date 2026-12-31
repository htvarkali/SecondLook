# How much more could a better ranking save?

The 4,096 highest-priority items held over 95% of the errors on failing checkpoints in both tasks. Even a ranking that let **every failure reject at the first read** would fall short of the 3% target in a model that fixes the 5,120-item read and the recorded costs outside validation. This post hoc calculation concerns the frozen **Single** arm. It does not cover the primary multistage Margin rule or alternative prefix sizes.

## What the ranking captured

For each of the 16 campaigns per task, reconstruct the margin ranking from Single's first two verified starts. Use the full predictions at every scheduled failure before the first hit on each of the six remaining starts. All 96 later starts per task had a first hit. The [audit](audit.py) checks their alignment with Single. Count the total errors $k$ and the errors $c$ in the group at each failure.

**Table 1.** Errors captured in the ranked group before the first passing checkpoint.

| Task | Failures | Group errors | Total errors | Share |
|---|---|---|---|---|
| Fashion-MNIST | 358 | 863,102 | 906,710 | 95.19% |
| KMNIST | 643 | 1,272,206 | 1,314,174 | 96.81% |

Single reads the group and 1,024 of the 8,192 remaining items. It uses a deterministic upper tail with a 1% risk cap. The pass allowances are 2,385 and 1,915 errors, respectively. Rejection avoids a 7,168-item suffix priced at $S=2.575667$ or $3.777153$ ms, the mean of 12 development measurements on each task. The zero-miss variant rejects only when the prefix alone exceeds the allowance.

The table reports **gross suffix credit in ms per later start**. The floor uses the [capture theorem](QUALITY.md) with the empirical histogram of $k$ and the observed pooled capture as a lower bound. It permits any mixture of placements meeting those constraints. The conditional mean uses every observed $(k,c)$ and averages over a fresh uniform complement. Replay uses the recorded prefix bits, including for the hypothetical zero-miss cutoff.

**Table 2.** Credit for avoiding a suffix, in ms per later start.

| Task | Rule | Floor | Conditional mean | Replay |
|---|---|---|---|---|
| Fashion-MNIST | Single | 5.974 | 8.214 | 8.129 |
| Fashion-MNIST | Zero misses | 1.408 | 6.590 | 6.546 |
| KMNIST | Single | 17.560 | 22.759 | 22.466 |
| KMNIST | Zero misses | 8.868 | 21.520 | 21.561 |

For example, Single rejected 303 Fashion-MNIST failures. Its replay credit is $303S/96$. At the same pooled capture the worst placement mixture has only 222.67 expected rejections. The average capture alone leaves considerable uncertainty about how often a panel clears the rejection boundary. On both profiles the zero-miss rule loses guaranteed credit, unlike the small exact example. These are conditional calculations on the recorded failure profiles. A single reused order can give realized credit below the floor on the mean. None of the columns provides a confidence bound for new campaigns.

## A ceiling on savings at the fixed prefix

Retain each arm's setup, training, initial packing and all ranking charges. Replace validation time alone by the sum of development prices for the actual chunk lengths. Count both anchor starts in full. All three arms returned 128 verified hits per task. Uniform's delayed KMNIST hit keeps its extra work. The calculation uses the cost per verified hit and examines only the point threshold from the [protocol](PROTOCOL.md). The actual study also required matching first hits and positive interval endpoints.

Restore every omitted suffix on Single's later failures to obtain a baseline $B$ in ms per verified hit. Hold all scheduled first hits fixed. With $j$ early rejections over these failures, the repriced bill is

$$
T(j)=B-Sj/128.
$$

The most optimistic value charges the prefix on all failures, even when the recorded predictions would require completion. With $k\le4096$ throughout, putting all errors in the group would realize this bound if placements could change freely at each checkpoint. A single learned ranking need not attain it.

**Table 3.** Repriced validation with all other recorded charges held fixed.

| ms per verified hit | Fashion-MNIST | KMNIST |
|---|---|---|
| Full | 69.349 | 122.660 |
| Uniform | 67.006 | 102.603 |
| Single | 69.017 | 104.013 |
| Single with all suffixes restored | 75.114 | 120.862 |
| Single with every failure rejected | 67.910 | 101.888 |
| 97% of the faster comparison bill | 64.996 | 99.525 |

Meeting the threshold would require 502.82 expected rejections from 358 failures on Fashion-MNIST and 723.08 from 643 on KMNIST. Even after granting all available rejections, an eight-start campaign would need to shed another 23.312 and 18.904 ms, respectively. For scale, the entire measured switch to Single, including score extraction, sorting and repacking with new tables, cost 22.266 and 19.159 ms per campaign. Eliminating that whole charge would still leave Fashion-MNIST short.

These prices replace the validation clocks, including decision and synchronization overhead. They are neither upper nor lower bounds on device time. The ceiling applies only to the stated accounting, with a fixed prefix, unchanged training and preparation bills, and successful first hits. A different implementation, acquisition cost, campaign length or schedule can change the conclusion. See the [measured results](summary.json) for the actual clocks.

## Numerical checks and reproduction

The [calculation](transfer.py) verifies the receipt manifests and replays the three arms. It uses the collector's integer [cutoffs](../priority/search.py). For the power calculation let $T_s(y)$ be the chance of observing at least $y$ errors in $b$ draws from $D$ items containing $s$ errors. Turn a uniformly chosen correct item into an error. A new crossing requires exactly $y-1$ sampled errors before the change. Thus

$$
T_{s+1}(y)=T_s(y)+\frac{b-y+1}{D-s}
\bigl[T_s(y-1)-T_s(y)\bigr].
$$

The code tabulates these tails in float64, merges the lower hulls and checks the dual against all feasible counts to within $10^{-8}$ expected rejections. The [tests](test_transfer.py) compare small populations to exact integer sums and rational credit bounds. The large-panel calculation is numerical.

From the repository root run `python -B synthesis/cache/transfer.py`. The synthetic checks run with `python -B synthesis/cache/test_transfer.py`.
