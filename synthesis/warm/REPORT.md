# A deployment that keeps its decision tables

The [transfer protocol](PROTOCOL.md) locked the policies and the changed criteria before this study. Earlier outcomes were known. Every strategy started with a separate empty store for each task. Only numerical thresholds carried over between campaigns. There were 320 distinct starts with ten arms per start, or 3,200 timed attempts on a shared M1 CPU.

The first 23,136 and last 12,288 elements of a new permutation of each earlier training pool served as training and validation examples. None of the validation items were in the earlier campaign panels. These items could have trained earlier development models. Both the training and validation sets changed, so an across-study difference cannot be attributed solely to caching.

The Margin versus Full and Uniform criterion **failed** across the two tasks. The criterion against every alternative strategy **failed**. This study requires exact first hits from Margin and Uniform. The earlier test also required agreement from every common-grid strategy and remains a failed test. Both equivalence checks together passed.

The audit checked 1,480 requests, 182 builds and 1,298 hits. There were 133 distinct keys and 284,908 distinct-key entries. Counting separate copies per arm gives 390,072 resident integer entries, excluding allocator and object overhead. Legacy duplicates Margin using Python integers. Python Uniform does this for Uniform. Other screens use certified intervals with exact fallback. Full and Late require no tables.

## Fashion-MNIST

Primary criterion failed. Strongest-control criterion failed. Cold covers eight attempts per arm and warm covers 152. First counts exact original first hits. Strict ms charges all attempts but credits only first hits. Bit Δ counts discrepancies with Full.

| Strategy | Hits | First | Delayed | Lost | Bit Δ | False rejects | All ms/hit | Cold | Warm | Strict ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 160 | 160 | 0 | 0 | 0 | 0 | 80.72 | 81.73 | 80.66 | 80.72 |
| Late | 160 | 59 | 101 | 0 | 0 | 0 | 64.47 | 66.74 | 64.35 | 174.82 |
| Uniform | 160 | 158 | 2 | 0 | 0 | 2 | 72.69 | 75.65 | 72.53 | 73.61 |
| Votes | 160 | 159 | 1 | 0 | 0 | 1 | 71.47 | 68.02 | 71.65 | 71.92 |
| Union | 160 | 159 | 1 | 0 | 0 | 1 | 71.79 | 83.63 | 71.17 | 72.25 |
| Bet | 160 | 159 | 1 | 0 | 0 | 1 | 79.63 | 79.85 | 79.62 | 80.13 |
| Single | 160 | 159 | 1 | 0 | 0 | 1 | 70.96 | 71.70 | 70.92 | 71.41 |
| Margin | 160 | 159 | 1 | 0 | 0 | 1 | 71.22 | 66.13 | 71.48 | 71.66 |
| Legacy | 160 | 159 | 1 | 0 | 0 | 1 | 72.47 | 80.97 | 72.03 | 72.93 |
| Python Uniform | 160 | 158 | 2 | 0 | 0 | 2 | 73.24 | 80.18 | 72.88 | 74.17 |

### Paired savings (%)

Each row compares Margin with the named alternative, except for the last row comparing accelerated Uniform against Python Uniform. Positive favors the first method. All includes cold and warm. The 97.5% percentile intervals apply only to the warm estimate, using 20,000 resamples of 19 paired campaigns. B1 and B2 show consecutive ten-campaign blocks. Omitted counts undefined eventual and strict resamples. Intervals condition on the realized start-up, panel and machine. Variable keys can leave residual dependence.

| Versus | All | Warm | Warm interval | B1 | B2 | Strict all | Strict warm | Strict interval | Omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 11.77 | 11.38 | [9.70, 12.96] | 11.81 | 11.73 | 11.21 | 10.79 | [8.09, 12.81] | 0 / 0 |
| Late | −10.47 | −11.09 | [−14.06, −8.27] | −7.87 | −13.08 | 59.01 | 58.80 | [48.93, 68.35] | 0 / 0 |
| Uniform | 2.03 | 1.45 | [−1.39, 3.97] | 1.86 | 2.19 | 2.64 | 2.10 | [−0.60, 4.46] | 0 / 0 |
| Votes | 0.36 | 0.24 | [−2.01, 2.54] | 0.80 | −0.07 | 0.36 | 0.24 | [−2.01, 2.54] | 0 / 0 |
| Union | 0.81 | −0.44 | [−1.56, 0.63] | 2.16 | −0.52 | 0.81 | −0.44 | [−1.56, 0.63] | 0 / 0 |
| Bet | 10.57 | 10.22 | [8.57, 11.86] | 10.91 | 10.23 | 10.57 | 10.22 | [8.57, 11.86] | 0 / 0 |
| Single | −0.36 | −0.79 | [−2.21, 0.44] | −0.34 | −0.38 | −0.36 | −0.79 | [−2.21, 0.44] | 0 / 0 |
| Legacy | 1.74 | 0.75 | [−1.21, 3.61] | 3.45 | 0.03 | 1.74 | 0.75 | [−1.21, 3.61] | 0 / 0 |
| Python Uniform | 2.77 | 1.92 | [−0.70, 4.25] | 2.57 | 2.96 | 3.38 | 2.57 | [0.00, 4.83] | 0 / 0 |
| Uniform vs Python Uniform | 0.76 | 0.48 | [−0.62, 1.60] | 0.72 | 0.79 | 0.76 | 0.48 | [−0.62, 1.60] | 0 / 0 |

### Reuse and costs

Costs are milliseconds per verified hit over all twenty campaigns. Packing includes store setup and table construction. A variable Union group can force new tables. Bet uses the initial uniform tables.

| Strategy | Cold builds | Later builds | Hits on keys | Entries | Model | Training | Validation | Pack | Extract | Rank | Repack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0 | 0 | 0 | 0 | 0.92 | 48.40 | 31.40 | 0.00 | 0.00 | 0.00 | 0.00 |
| Late | 0 | 0 | 0 | 0 | 0.91 | 51.54 | 12.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| Uniform | 3 | 0 | 57 | 7158 | 0.89 | 47.62 | 23.25 | 0.93 | 0.00 | 0.00 | 0.00 |
| Votes | 6 | 0 | 114 | 14316 | 0.89 | 47.69 | 20.86 | 0.90 | 0.01 | 0.14 | 0.98 |
| Union | 6 | 51 | 63 | 136002 | 0.89 | 47.90 | 20.88 | 0.92 | 0.01 | 0.14 | 1.06 |
| Bet | 3 | 0 | 57 | 7158 | 0.89 | 47.34 | 29.46 | 0.92 | 0.01 | 0.01 | 1.00 |
| Single | 4 | 0 | 76 | 9544 | 0.88 | 47.04 | 20.63 | 0.93 | 0.09 | 0.39 | 1.00 |
| Margin | 6 | 0 | 114 | 14316 | 0.88 | 47.78 | 20.17 | 0.91 | 0.08 | 0.39 | 1.00 |
| Legacy | 6 | 0 | 114 | 14316 | 0.89 | 48.44 | 20.36 | 1.11 | 0.08 | 0.39 | 1.20 |
| Python Uniform | 3 | 0 | 57 | 7158 | 0.90 | 47.95 | 23.25 | 1.15 | 0.00 | 0.00 | 0.00 |

## KMNIST

Primary criterion passed. Strongest-control criterion failed. Cold covers eight attempts per arm and warm covers 152. First counts exact original first hits. Strict ms charges all attempts but credits only first hits. Bit Δ counts discrepancies with Full.

| Strategy | Hits | First | Delayed | Lost | Bit Δ | False rejects | All ms/hit | Cold | Warm | Strict ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 160 | 160 | 0 | 0 | 0 | 0 | 106.53 | 102.68 | 106.73 | 106.53 |
| Late | 160 | 39 | 121 | 0 | 0 | 0 | 79.09 | 75.14 | 79.30 | 324.46 |
| Uniform | 160 | 160 | 0 | 0 | 0 | 0 | 96.51 | 95.18 | 96.58 | 96.51 |
| Votes | 160 | 160 | 0 | 0 | 0 | 0 | 93.90 | 91.85 | 94.01 | 93.90 |
| Union | 160 | 159 | 1 | 0 | 0 | 1 | 93.43 | 89.49 | 93.64 | 94.02 |
| Bet | 160 | 160 | 0 | 0 | 0 | 0 | 104.27 | 99.40 | 104.53 | 104.27 |
| Single | 160 | 160 | 0 | 0 | 0 | 0 | 93.64 | 89.24 | 93.87 | 93.64 |
| Margin | 160 | 160 | 0 | 0 | 0 | 0 | 91.36 | 89.69 | 91.45 | 91.36 |
| Legacy | 160 | 160 | 0 | 0 | 0 | 0 | 92.32 | 95.45 | 92.15 | 92.32 |
| Python Uniform | 160 | 160 | 0 | 0 | 0 | 0 | 96.14 | 96.36 | 96.13 | 96.14 |

### Paired savings (%)

Each row compares Margin with the named alternative, except for the last row comparing accelerated Uniform against Python Uniform. Positive favors the first method. All includes cold and warm. The 97.5% percentile intervals apply only to the warm estimate, using 20,000 resamples of 19 paired campaigns. B1 and B2 show consecutive ten-campaign blocks. Omitted counts undefined eventual and strict resamples. Intervals condition on the realized start-up, panel and machine. Variable keys can leave residual dependence.

| Versus | All | Warm | Warm interval | B1 | B2 | Strict all | Strict warm | Strict interval | Omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 14.24 | 14.32 | [12.56, 16.00] | 13.55 | 14.92 | 14.24 | 14.32 | [12.56, 16.00] | 0 / 0 |
| Late | −15.52 | −15.33 | [−18.25, −12.36] | −16.08 | −14.96 | 71.84 | 71.93 | [62.11, 81.15] | 0 / 0 |
| Uniform | 5.33 | 5.31 | [3.12, 7.35] | 5.66 | 5.00 | 5.33 | 5.31 | [3.12, 7.35] | 0 / 0 |
| Votes | 2.70 | 2.72 | [1.40, 3.89] | 2.34 | 3.06 | 2.70 | 2.72 | [1.40, 3.89] | 0 / 0 |
| Union | 2.22 | 2.34 | [−0.12, 5.40] | 0.49 | 3.90 | 2.83 | 2.98 | [0.21, 6.28] | 0 / 0 |
| Bet | 12.38 | 12.51 | [10.21, 14.56] | 11.61 | 13.15 | 12.38 | 12.51 | [10.21, 14.56] | 0 / 0 |
| Single | 2.43 | 2.58 | [0.54, 4.88] | 1.24 | 3.59 | 2.43 | 2.58 | [0.54, 4.88] | 0 / 0 |
| Legacy | 1.04 | 0.77 | [−0.95, 2.51] | 1.47 | 0.61 | 1.04 | 0.77 | [−0.95, 2.51] | 0 / 0 |
| Python Uniform | 4.97 | 4.87 | [2.92, 6.54] | 5.31 | 4.63 | 4.97 | 4.87 | [2.92, 6.54] | 0 / 0 |
| Uniform vs Python Uniform | −0.38 | −0.47 | [−1.98, 0.88] | −0.37 | −0.39 | −0.38 | −0.47 | [−1.98, 0.88] | 0 / 0 |

### Reuse and costs

Costs are milliseconds per verified hit over all twenty campaigns. Packing includes store setup and table construction. A variable Union group can force new tables. Bet uses the initial uniform tables.

| Strategy | Cold builds | Later builds | Hits on keys | Entries | Model | Training | Validation | Pack | Extract | Rank | Repack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0 | 0 | 0 | 0 | 1.04 | 63.36 | 42.13 | 0.00 | 0.00 | 0.00 | 0.00 |
| Late | 0 | 0 | 0 | 0 | 1.03 | 67.57 | 10.48 | 0.00 | 0.00 | 0.00 | 0.00 |
| Uniform | 3 | 0 | 57 | 5748 | 1.01 | 62.77 | 31.79 | 0.93 | 0.00 | 0.00 | 0.00 |
| Votes | 6 | 0 | 114 | 11496 | 1.00 | 63.01 | 27.82 | 0.91 | 0.01 | 0.13 | 1.02 |
| Union | 6 | 57 | 57 | 120708 | 1.01 | 62.85 | 27.37 | 0.95 | 0.01 | 0.14 | 1.10 |
| Bet | 3 | 0 | 57 | 5748 | 1.01 | 63.38 | 37.97 | 0.92 | 0.01 | 0.01 | 0.98 |
| Single | 4 | 0 | 76 | 7664 | 1.03 | 63.47 | 26.73 | 0.92 | 0.08 | 0.40 | 1.01 |
| Margin | 6 | 0 | 114 | 11496 | 1.01 | 62.51 | 25.47 | 0.91 | 0.08 | 0.39 | 0.98 |
| Legacy | 6 | 0 | 114 | 11496 | 1.01 | 62.96 | 25.64 | 1.09 | 0.08 | 0.39 | 1.14 |
| Python Uniform | 3 | 0 | 57 | 5748 | 1.01 | 62.55 | 31.47 | 1.10 | 0.00 | 0.00 | 0.00 |

## Verification

This [design](https://github.com/htvarkali/SecondLook/commit/4b458bc732f5eb7f6ab361d1c2a9ba937e9b09f9) preceded the [session](results/session.json). The [inventory](results/complete.json) binds 400 campaign records and the session. The [analysis](analysis.py) recomputes the [summary](summary.json) from clocks, predictions, cached margins, cutoff requests and decisions. The [guide](../cache/README.md) includes reproduction commands. As in previous campaigns, common input loading, offline model selection, compilation and audit serialization are outside the repeated training metric. These estimates do not characterize a standalone single run, an unseen data source or another device.
