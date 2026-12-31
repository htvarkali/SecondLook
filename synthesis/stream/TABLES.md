# Paired timing evidence

Each row sums 24 attempts including every miss. Times are milliseconds. The sorted margin pass, if selected, is inside the clock. The last arm can skip an eligible first crossing.

| Host | Data | Order / stride | Full | Cut | Eager | Dual | Immediate | Window | Delay |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| m1 | har | iid1 | 5822.42 | 2142.89 | 3563.50 | 1189.07 | 1499.86 | 774.08 | 585.61 |
| m1 | har | iid4 | 1875.23 | 940.73 | 1231.81 | 874.28 | 809.68 | 877.87 | 443.15 |
| m1 | har | file1 | 10849.41 | 2601.79 | 5949.96 | 2035.06 | 1530.39 | 934.11 | 546.62 |
| m1 | isolet | iid1 | 4662.72 | 2398.51 | 3852.73 | 1195.11 | 1505.10 | 920.66 | 659.60 |
| m1 | isolet | iid4 | 1360.48 | 837.55 | 1024.09 | 745.60 | 672.86 | 620.83 | 485.72 |
| m1 | isolet | file1 | 3808.67 | 1984.81 | 3261.66 | 1042.10 | 1170.41 | 734.09 | 611.31 |
| linux | har | iid1 | 27809.30 | 13096.51 | 8517.20 | 6956.37 | 5410.01 | 4077.05 | 3083.75 |
| linux | har | iid4 | 9024.53 | 4892.60 | 4603.54 | 4405.71 | 3025.34 | 2933.83 | 1815.05 |
| linux | har | file1 | 53981.81 | 18135.87 | 16928.69 | 13390.95 | 5947.10 | 4834.13 | 2815.24 |
| linux | isolet | iid1 | 27830.43 | 17297.51 | 9799.86 | 8279.23 | 6325.99 | 5694.43 | 3712.97 |
| linux | isolet | iid4 | 7927.67 | 5316.14 | 4323.36 | 4028.50 | 3110.60 | 3054.71 | 2180.74 |
| linux | isolet | file1 | 23097.39 | 14021.73 | 8202.60 | 6963.95 | 5257.65 | 4450.14 | 3289.09 |

## Versus the fastest measured exact control

The lower endpoint is the 0.05/12 paired bootstrap quantile. Pairs counts seeds that favor Window over the control selected on the entire cell. A win requires 12 hits, positive lower endpoint and 5% point savings.

| Host | Data | Order / stride | Best | Saved | Lower | Pairs | Hits | Win |
|---|---|---|---|---:|---:|---:|---:|---|
| m1 | har | iid1 | Dual | 34.90% | 31.79% | 24 | 24 | True |
| m1 | har | iid4 | Immediate | -8.42% | -58.51% | 20 | 24 | False |
| m1 | har | file1 | Immediate | 38.96% | 17.73% | 23 | 0 | False |
| m1 | isolet | iid1 | Dual | 22.96% | 18.45% | 24 | 23 | True |
| m1 | isolet | iid4 | Immediate | 7.73% | -6.64% | 19 | 22 | False |
| m1 | isolet | file1 | Dual | 29.56% | 25.30% | 24 | 24 | True |
| linux | har | iid1 | Immediate | 24.64% | 17.13% | 23 | 24 | True |
| linux | har | iid4 | Immediate | 3.02% | 1.80% | 23 | 24 | False |
| linux | har | file1 | Immediate | 18.71% | 18.20% | 24 | 0 | False |
| linux | isolet | iid1 | Immediate | 9.98% | 7.73% | 24 | 23 | True |
| linux | isolet | iid4 | Immediate | 1.80% | -0.19% | 17 | 22 | False |
| linux | isolet | file1 | Immediate | 15.36% | 14.87% | 24 | 24 | True |

## Work and delay sensitivity

Window rows omitted are relative to scoring every row at every check. Reorder measures just the sort and permutation in milliseconds. The extra rows for a ranking pass also count in time and rows. The last three columns give Window savings relative to Delay, the number of changed first crossings and the subset lost entirely.

| Host | Data | Order / stride | Checks | Rows omitted | Reorder | vs Delay | Changed | Lost |
|---|---|---|---:|---:|---:|---:|---:|---:|
| m1 | har | iid1 | 2417 | 51.19% | 0.00 | -32.18% | 0 | 0 |
| m1 | har | iid4 | 761 | 50.03% | 149.48 | -98.10% | 1 | 0 |
| m1 | har | file1 | 4608 | 68.80% | 0.00 | -70.89% | 0 | 0 |
| m1 | isolet | iid1 | 3867 | 35.66% | 0.00 | -39.58% | 0 | 0 |
| m1 | isolet | iid4 | 1045 | 33.19% | 0.00 | -27.82% | 0 | 0 |
| m1 | isolet | file1 | 3199 | 42.38% | 32.93 | -20.09% | 0 | 0 |
| linux | har | iid1 | 2417 | 51.19% | 0.00 | -32.21% | 0 | 0 |
| linux | har | iid4 | 761 | 50.03% | 51.47 | -61.64% | 1 | 0 |
| linux | har | file1 | 4608 | 68.80% | 0.00 | -71.71% | 0 | 0 |
| linux | isolet | iid1 | 3867 | 35.66% | 0.00 | -53.37% | 0 | 0 |
| linux | isolet | iid4 | 1045 | 33.19% | 0.00 | -40.08% | 0 | 0 |
| linux | isolet | file1 | 3199 | 42.38% | 21.02 | -35.30% | 0 | 0 |

## Development cost on M1

These totals include all development curves and grid entries, excluding warm-up. Test timing assumes the policy lock is already available.

| Component | Seconds |
|---|---:|
| Curves | 1.8626 |
| Full | 3.3780 |
| Cut | 7.1406 |
| Eager | 2.6715 |
| Dual | 6.2894 |
| Immediate | 6.3842 |
| Window | 5.9898 |
| Total | 33.7160 |

## Cross-host comparison

* har has 0 differing dense counts across 10,368 matched checks.
* isolet has 0 differing dense counts across 10,368 matched checks.

## Exploratory arithmetic diagnostic

For each arm, count only the multiplications in validation matrix products. The fastest exact arm and the least arithmetic may differ. The final column is Window savings against the latter in multiplications, with no attempt to translate those counts into seconds. Peak is the mean of each trajectory’s best observed dense accuracy at eligible checkpoints across the entire 192-step replay, including after a hit. It cannot estimate accuracy on unseen data.

| Host | Data | Order / stride | Peak | Fewest exact control products | Window (billions) | Products saved |
|---|---|---|---:|---|---:|---:|
| m1 | har | iid1 | 86.90% | Eager | 37.959 | 23.90% |
| m1 | har | iid4 | 85.77% | Immediate | 39.045 | 0.81% |
| m1 | har | file1 | 59.42% | Immediate | 33.703 | 10.69% |
| m1 | isolet | iid1 | 73.59% | Immediate | 43.411 | 4.08% |
| m1 | isolet | iid4 | 71.97% | Immediate | 34.870 | -4.73% |
| m1 | isolet | file1 | 76.54% | Immediate | 33.914 | 10.13% |
| linux | har | iid1 | 86.90% | Eager | 37.959 | 23.90% |
| linux | har | iid4 | 85.77% | Immediate | 39.045 | 0.81% |
| linux | har | file1 | 59.42% | Immediate | 33.703 | 10.69% |
| linux | isolet | iid1 | 73.59% | Immediate | 43.411 | 4.08% |
| linux | isolet | iid4 | 71.97% | Immediate | 34.870 | -4.73% |
| linux | isolet | file1 | 76.54% | Immediate | 33.914 | 10.13% |

## Delay exposure by host

* m1 recorded 1 differences across 144 pairs. Delay used 3.332 s and Window used 4.862 s in this mix.
* linux recorded 1 differences across 144 pairs. Delay used 16.897 s and Window used 25.044 s in this mix.

## Exploratory tuning payback on M1

Assume the fastest exact competitor is already available for free. Charge Window all its grid runs for this condition. Targets, data and the attempt mix are fixed and available. Divide this cost by the observed mean time difference, rounding positive break-even counts up. These are projections assuming repeated jobs behave like the sample. They are not new timings or guarantees. No payback is projected for nonpositive savings. An unsuccessful search ending earlier still saves time.

| Data | Order / stride | Window grid (ms) | Mean saved (ms) | Attempts to recover |
|---|---|---:|---:|---:|
| har | iid1 | 787.59 | 17.29 | 46 |
| har | iid4 | 668.60 | -2.84 | None |
| har | file1 | 1003.62 | 24.84 | 41 |
| isolet | iid1 | 1480.82 | 11.44 | 130 |
| isolet | iid4 | 905.90 | 2.17 | 418 |
| isolet | file1 | 1143.27 | 12.83 | 90 |

## First-hit sensitivity to cadence

Exploratory comparison of the shuffled trajectories. The models see the same minibatches. Every fourth dense count is identical to the other cadence’s corresponding count. Each trajectory enters once because both CPUs agreed. Reversal means a hit immediately followed by failure. The median and maximum extra training steps are conditional on passing both cadences, including ties. Changed includes the subset of successes lost entirely.

| Data | Hits | Next step observed | Reversals | Changed | Lost | Both passed | Median extra | Maximum extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| har | 24 | 24 | 20 | 18 | 0 | 24 | 18.0 | 77 |
| isolet | 23 | 23 | 14 | 19 | 1 | 22 | 6.5 | 42 |
