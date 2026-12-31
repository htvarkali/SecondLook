# Lower bound and actual validation work

Post hoc reconstruction of the published runs, with no new timing measurements. Each row totals 24 attempts. Both hosts had the same product counts. For its own fixed sequence of row counts each arm has a different minimum. All entries are billions of scalar multiplications in matrix products. Excess is relative to that arm’s minimum.

A reset rebuilds a tile when propagating its missing updates could use fewer products. Unused products are cross-products bought but never applied. A full check at a sort boundary prevents any additional penalty for changing the order, conditional on the row counts. The full check itself still costs work. No gradient, sorting, packing or synchronization cost enters this diagnostic. Direct arithmetic, cache reuse and the two excess terms are checked as integers before rounding.

| Data | Order / stride | Arm | Minimum | Reset excess | Unused | Actual | Excess |
|---|---|---|---:|---:|---:|---:|---:|
| har | file1 | Cut | 32.6780 | 278.6552 | 0.0000 | 311.3332 | 852.73% |
| har | file1 | Delay | 18.4542 | 0.0000 | 0.6270 | 19.0812 | 3.40% |
| har | file1 | Dual | 90.7899 | 0.0000 | 0.0000 | 90.7899 | 0.00% |
| har | file1 | Eager | 90.7899 | 0.0000 | 0.0000 | 90.7899 | 0.00% |
| har | file1 | Full | 90.7899 | 906.9434 | 0.0000 | 997.7333 | 998.95% |
| har | file1 | Immediate | 32.6780 | 5.0582 | 0.0000 | 37.7363 | 15.48% |
| har | file1 | Window | 32.6780 | 0.0000 | 1.0254 | 33.7034 | 3.14% |
| har | iid1 | Cut | 35.2804 | 197.8656 | 0.0000 | 233.1461 | 560.84% |
| har | iid1 | Delay | 24.5821 | 0.0000 | 5.0771 | 29.6591 | 20.65% |
| har | iid1 | Dual | 49.8791 | 0.0000 | 4.8074 | 54.6865 | 9.64% |
| har | iid1 | Eager | 49.8791 | 0.0000 | 0.0000 | 49.8791 | 0.00% |
| har | iid1 | Full | 49.8791 | 473.4546 | 0.0000 | 523.3336 | 949.20% |
| har | iid1 | Immediate | 35.2804 | 22.5085 | 0.0000 | 57.7890 | 63.80% |
| har | iid1 | Window | 32.6576 | 0.0000 | 5.3016 | 37.9592 | 16.23% |
| har | iid4 | Cut | 37.1177 | 45.2192 | 0.0000 | 82.3368 | 121.83% |
| har | iid4 | Delay | 20.3539 | 0.8607 | 0.0000 | 21.2147 | 4.23% |
| har | iid4 | Dual | 55.2380 | 0.0000 | 5.7314 | 60.9694 | 10.38% |
| har | iid4 | Eager | 55.2380 | 0.0000 | 0.0000 | 55.2380 | 0.00% |
| har | iid4 | Full | 55.2380 | 109.5352 | 0.0000 | 164.7732 | 198.30% |
| har | iid4 | Immediate | 37.1177 | 2.2463 | 0.0000 | 39.3639 | 6.05% |
| har | iid4 | Window | 37.1177 | 0.2314 | 1.6960 | 39.0451 | 5.19% |
| isolet | file1 | Cut | 32.8546 | 206.2258 | 0.0000 | 239.0804 | 627.69% |
| isolet | file1 | Delay | 23.1403 | 0.0319 | 0.7894 | 23.9617 | 3.55% |
| isolet | file1 | Dual | 49.3642 | 0.0000 | 0.8172 | 50.1813 | 1.66% |
| isolet | file1 | Eager | 49.3642 | 0.0000 | 0.0000 | 49.3642 | 0.00% |
| isolet | file1 | Full | 49.3642 | 365.5743 | 0.0000 | 414.9385 | 740.57% |
| isolet | file1 | Immediate | 32.8546 | 4.8820 | 0.0000 | 37.7366 | 14.86% |
| isolet | file1 | Window | 32.8546 | 0.0822 | 0.9775 | 33.9143 | 3.23% |
| isolet | iid1 | Cut | 39.6108 | 253.3953 | 0.0000 | 293.0061 | 639.71% |
| isolet | iid1 | Delay | 25.8866 | 0.0000 | 2.7227 | 28.6093 | 10.52% |
| isolet | iid1 | Dual | 59.0951 | 0.0000 | 2.6305 | 61.7256 | 4.45% |
| isolet | iid1 | Eager | 59.0951 | 0.0000 | 0.0000 | 59.0951 | 0.00% |
| isolet | iid1 | Full | 59.0951 | 442.4888 | 0.0000 | 501.5839 | 748.77% |
| isolet | iid1 | Immediate | 39.6108 | 5.6456 | 0.0000 | 45.2564 | 14.25% |
| isolet | iid1 | Window | 40.7598 | 0.0000 | 2.6511 | 43.4109 | 6.50% |
| isolet | iid4 | Cut | 32.5106 | 51.5552 | 0.0000 | 84.0659 | 158.58% |
| isolet | iid4 | Delay | 20.8717 | 0.4382 | 0.0000 | 21.3099 | 2.10% |
| isolet | iid4 | Dual | 46.7139 | 0.0000 | 1.8055 | 48.5195 | 3.87% |
| isolet | iid4 | Eager | 46.7139 | 0.0000 | 0.0000 | 46.7139 | 0.00% |
| isolet | iid4 | Full | 46.7139 | 88.8318 | 0.0000 | 135.5457 | 190.16% |
| isolet | iid4 | Immediate | 32.5106 | 0.7843 | 0.0000 | 33.2950 | 2.41% |
| isolet | iid4 | Window | 32.8995 | 0.0000 | 1.9708 | 34.8703 | 5.99% |
