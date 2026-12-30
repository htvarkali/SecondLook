# What if every intermediate decision were free?

We charge a single monotone lower price per exit and allow extra looks at no cost. A full check costs at least the cheapest completion, including direct. At a rejection we assume the bill is at least the smallest mean rejection price at that length or any larger length, clipped to the cheapest completion. These are explicit **model assumptions** using synthetic means. We have no hardware guarantee for those floors. The grid uses 11 lengths with ordering free. Eager and deferred use three lengths with permutation priced. All use fresh uniform observations, per-check risk 1% and the same 36 packed reference starts per task.

| Task | Model | Rejection lengths | One look | Any number of looks, upper bound | Perfect rejection, upper bound |
|---|---|---:|---:|---:|---:|
| noisy100 | grid | 11 | 2.5149% | 4.5318% | 10.9975% |
| noisy100 | eager | 3 | 2.3409% | 3.9925% | 10.3057% |
| noisy100 | deferred | 3 | 2.6198% | 4.6009% | 11.7149% |
| tiny200 | grid | 11 | 5.9925% | 10.6243% | 25.7660% |
| tiny200 | eager | 3 | 5.6799% | 10.0276% | 26.5252% |
| tiny200 | deferred | 3 | 6.4840% | 10.9520% | 28.6846% |

All columns concern expected time per verified hit. The middle column sums the largest possible cumulative rejection probabilities at each deadline with nonnegative reward differences. Those best tests need not be jointly attainable. The last column gives every failure the earliest possible exit and every success the cheapest completion. All totals include failed checks and use a common training residual per price scenario. See the [argument](SPENDING.md) and [one-look calculation](BOUNDS.md).
