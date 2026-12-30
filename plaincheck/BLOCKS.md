# Exploratory sensitivity for the plain cohort

Verified 432 receipts against session SHA-256 `a0f804b77beace7bf5e11d68dd95d560f92f91f6ab3ed313739a53b814fa94bb`.
Use alongside the frozen replay. These diagnostics do not change either study’s criteria.

First and Later count rejected passing checks at and after full’s first hit, respectively. Terminal misses overlap those columns. Unknown counts unresolved rejections. Complete checks and terminal audits fix the total under order invariance. For prefixes alone we intersect each count’s possible range without assuming shared order. Later checks depend on earlier decisions. Unvisited checks are excluded. These counts cannot establish a 1% risk limit.

Savings use total wall time divided by verified hits, charging every failure. Positive percentages favor the first arm. Each omission drops the same six consecutive seeds from both arms in ascending seed order. The six estimates overlap.

## noisy100 · seeds 841000–841035

Full had 36 first hits available to each screen.

| Arm | Hits / 36 | ms per hit | Rejections | First | Later | Terminal | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 36 | 387.662 | 0 | 0 | 0 | 0 | 0 |
| packed | 36 | 370.302 | 0 | 0 | 0 | 0 | 0 |
| fixed | 36 | 375.225 | 35 | 0 | 0 | 0 | 0 |
| flat | 36 | 376.250 | 0 | 0 | 0 | 0 | 0 |
| fresh | 36 | 373.026 | 30 | 0 | 0 | 0 | 0 |
| history | 36 | 369.893 | 33 | 0 | 0 | 0 | 0 |

| Savings (%) | All | Omit 1 | Omit 2 | Omit 3 | Omit 4 | Omit 5 | Omit 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed vs full | 4.478 | 3.657 | 4.775 | 4.844 | 4.590 | 4.517 | 4.488 |
| history vs packed | 0.111 | -0.170 | -0.330 | -0.710 | 1.032 | 0.620 | 0.224 |
| history vs full | 4.584 | 3.494 | 4.461 | 4.169 | 5.575 | 5.109 | 4.702 |
| history vs fresh | 0.840 | 0.407 | 0.372 | 0.653 | 1.397 | 1.264 | 0.961 |
| fixed vs packed | -1.329 | -1.576 | -2.002 | 0.098 | -1.697 | -1.227 | -1.539 |
| flat vs full | 2.944 | 1.679 | 3.540 | 2.722 | 3.531 | 3.162 | 3.023 |
| packed vs flat | 1.581 | 2.012 | 1.280 | 2.181 | 1.098 | 1.398 | 1.510 |

## tiny200 · seeds 842000–842035

Full had 36 first hits available to each screen.

| Arm | Hits / 36 | ms per hit | Rejections | First | Later | Terminal | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 36 | 488.659 | 0 | 0 | 0 | 0 | 0 |
| packed | 36 | 459.202 | 0 | 0 | 0 | 0 | 0 |
| fixed | 36 | 447.623 | 82 | 0 | 0 | 0 | 0 |
| flat | 36 | 482.892 | 0 | 0 | 0 | 0 | 0 |
| fresh | 36 | 456.625 | 91 | 0 | 0 | 0 | 0 |
| history | 36 | 460.220 | 96 | 0 | 0 | 0 | 0 |

| Savings (%) | All | Omit 1 | Omit 2 | Omit 3 | Omit 4 | Omit 5 | Omit 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed vs full | 6.028 | 5.335 | 5.807 | 6.598 | 6.227 | 6.087 | 6.111 |
| history vs packed | -0.222 | -0.601 | 0.894 | -0.357 | -0.322 | -0.155 | -0.785 |
| history vs full | 5.820 | 4.766 | 6.649 | 6.265 | 5.925 | 5.941 | 5.374 |
| history vs fresh | -0.787 | -1.021 | -0.062 | -0.698 | -0.969 | -0.913 | -1.054 |
| fixed vs packed | 2.522 | 3.217 | 2.296 | 1.744 | 3.027 | 2.365 | 2.466 |
| flat vs full | 1.180 | 0.902 | 1.075 | 1.308 | 1.375 | 1.176 | 1.243 |
| packed vs flat | 4.906 | 4.473 | 4.783 | 5.360 | 4.920 | 4.969 | 4.929 |
