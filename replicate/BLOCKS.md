# Exploratory sensitivity for the residual cohort

Verified 432 receipts against session SHA-256 `4e5b0a6627cc25abd36415112143ad0c356522c9ef5ce31ff761b9867a1331b5`.
Use alongside the frozen replay. These diagnostics do not change either study’s criteria.

First and Later count rejected passing checks at and after full’s first hit, respectively. Terminal misses overlap those columns. Unknown counts unresolved rejections. Complete checks and terminal audits fix the total under order invariance. For prefixes alone we intersect each count’s possible range without assuming shared order. Later checks depend on earlier decisions. Unvisited checks are excluded. These counts cannot establish a 1% risk limit.

Savings use total wall time divided by verified hits, charging every failure. Positive percentages favor the first arm. Each omission drops the same six consecutive seeds from both arms in ascending seed order. The six estimates overlap.

## noisy100 · seeds 731000–731035

Full had 32 first hits available to each screen.

| Arm | Hits / 36 | ms per hit | Rejections | First | Later | Terminal | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 32 | 1277.502 | 0 | 0 | 0 | 0 | 0 |
| fixed | 32 | 1129.923 | 195 | 0 | 0 | 0 | 0 |
| adaptive | 32 | 1085.720 | 207 | 0 | 0 | 0 | 0 |
| joint | 32 | 1084.273 | 208 | 0 | 0 | 0 | 0 |
| pair | 32 | 1102.122 | 188 | 0 | 0 | 0 | 0 |
| flexible | 32 | 1119.366 | 198 | 0 | 0 | 0 | 0 |

| Savings (%) | All | Omit 1 | Omit 2 | Omit 3 | Omit 4 | Omit 5 | Omit 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint vs full | 15.125 | 14.003 | 15.945 | 15.410 | 15.411 | 15.512 | 14.416 |
| joint vs fixed | 4.040 | 3.918 | 4.560 | 3.385 | 4.067 | 4.064 | 4.239 |
| joint vs pair | 1.620 | 1.426 | 2.022 | 1.169 | 1.753 | 1.513 | 1.826 |
| joint vs flexible | 3.135 | 3.172 | 1.817 | 3.118 | 3.455 | 3.452 | 3.728 |
| adaptive vs flexible | 3.006 | 3.026 | 1.129 | 2.982 | 3.681 | 3.506 | 3.603 |

## tiny200 · seeds 732000–732035

Full had 17 first hits available to each screen.

| Arm | Hits / 36 | ms per hit | Rejections | First | Later | Terminal | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 17 | 3381.876 | 0 | 0 | 0 | 0 | 0 |
| fixed | 17 | 2758.031 | 377 | 0 | 0 | 0 | 0 |
| adaptive | 17 | 2646.020 | 408 | 0 | 0 | 0 | 0 |
| joint | 17 | 2645.148 | 412 | 0 | 0 | 0 | 0 |
| pair | 17 | 2710.582 | 376 | 0 | 0 | 0 | 0 |
| flexible | 17 | 2700.345 | 400 | 0 | 0 | 0 | 0 |

| Savings (%) | All | Omit 1 | Omit 2 | Omit 3 | Omit 4 | Omit 5 | Omit 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint vs full | 21.785 | 20.560 | 21.365 | 22.411 | 22.229 | 21.887 | 22.148 |
| joint vs fixed | 4.093 | 4.043 | 2.949 | 4.350 | 4.446 | 4.532 | 4.162 |
| joint vs pair | 2.414 | 2.716 | 2.515 | 2.258 | 1.882 | 2.628 | 2.503 |
| joint vs flexible | 2.044 | 1.288 | 1.821 | 3.095 | 1.896 | 2.115 | 2.001 |
| adaptive vs flexible | 2.012 | 1.343 | 1.674 | 3.076 | 1.775 | 2.141 | 2.014 |
