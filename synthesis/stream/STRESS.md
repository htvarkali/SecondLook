# A control that minimizes multiplication count

## Training time including ranking

Each row totals milliseconds over 24 new starts on the M1. Only Delay may skip eligible checks.

| Data | Cell | Full | Cut | Eager | Dual | Immediate | Window | Delay | Demand | DemandRank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| har | iid1 | 5416.16 | 2021.15 | 3089.02 | 1134.24 | 1420.05 | 745.86 | 604.62 | 1365.83 | 1385.53 |
| har | iid4 | 1815.99 | 874.94 | 1194.74 | 853.46 | 860.71 | 772.45 | 440.19 | 748.69 | 767.14 |
| har | file1 | 10678.66 | 2480.68 | 5803.28 | 1977.97 | 1355.10 | 815.63 | 507.78 | 1457.10 | 1553.79 |
| isolet | iid1 | 4359.05 | 2214.92 | 3455.19 | 1094.73 | 1203.46 | 863.44 | 675.16 | 1514.81 | 1261.97 |
| isolet | iid4 | 1282.53 | 768.65 | 928.95 | 699.12 | 583.59 | 564.99 | 447.72 | 604.35 | 609.08 |
| isolet | file1 | 3606.58 | 1852.05 | 2887.35 | 1015.80 | 1043.47 | 699.11 | 548.08 | 1224.99 | 1042.19 |

## Registered comparison

Percentage time saved by Window relative to the fastest of seven exact controls. The lower endpoint uses the 0.05/6 quantile. Changed counts Delay outcomes that differ from the exact crossing or exhaustion.

| Data | Cell | Fastest control | Saved | Lower | Hits | Win | Changed |
|---|---|---|---:|---:|---:|---|---:|
| har | iid1 | Dual | 34.24% | 30.44% | 24 | True | 0 |
| har | iid4 | Demand | -3.17% | -20.07% | 24 | False | 1 |
| har | file1 | Immediate | 39.81% | 36.43% | 0 | False | 0 |
| isolet | iid1 | Dual | 21.13% | 14.01% | 23 | True | 0 |
| isolet | iid4 | Immediate | 3.19% | -4.73% | 21 | False | 0 |
| isolet | file1 | Dual | 31.18% | 27.75% | 24 | True | 0 |

## Holding the ranking fixed

Both policies visit the same rows. Extra work is Window’s percentage above the minimum scalar multiplication count for validation matrix products. Time savings include training and all in-loop costs. Positive values indicate faster Window.

| Data | Cell | Control | Minimum (billions) | Window (billions) | Extra work | Time saved |
|---|---|---|---:|---:|---:|---:|
| har | iid1 | Demand | 32.605 | 37.668 | 15.53% | 45.39% |
| har | iid4 | DemandRank | 38.518 | 40.434 | 4.97% | -0.69% |
| har | file1 | Demand | 32.780 | 33.807 | 3.13% | 44.02% |
| isolet | iid1 | Demand | 39.469 | 42.069 | 6.59% | 43.00% |
| isolet | iid4 | Demand | 31.604 | 33.528 | 6.09% | 6.51% |
| isolet | file1 | DemandRank | 32.102 | 33.068 | 3.01% | 32.92% |
