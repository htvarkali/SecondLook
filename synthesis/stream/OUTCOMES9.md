# Do the cost forecasts transfer?

The [protocol](TRANSFER9.md) and [locked choices](forecast9.json) define six comparisons. Proxy is the worst relative saving at the two price endpoints on development. Measured savings compare Price against the fastest of seven exact controls on evaluation. Lower is the adjusted lower bootstrap endpoint. Each cell has 24 fresh starts.

| Data | Cell | Proxy | Forecast | Best | Saved | Lower | Hits | Win |
|---|---|---:|---|---|---:|---:|---:|---|
| usps | iid1 | 20.05% | True | Immediate | 22.91% | 19.74% | 23 | True |
| usps | iid4 | 1.03% | False | DemandRank | 2.85% | -4.09% | 19 | False |
| usps | file1 | 20.28% | True | DemandRank | 31.10% | 19.73% | 11 | False |
| gas | iid1 | 14.26% | True | DemandRank | 6.40% | 2.43% | 2 | False |
| gas | iid4 | 5.11% | True | DemandRank | -22.37% | -29.46% | 1 | False |
| gas | file1 | 23.65% | True | DemandRank | 4.53% | 0.51% | 3 | False |

Price classified 2/6, always predicting no win classified 5/6 and predicting a win at stride one classified 3/6. These are dependent comparisons on two panels.

## Secondary comparisons

Entries are percentage time saved by Price. Same means Tuned and Price chose identical configurations and ran separately. Eight includes Tuned. Delay may miss an earlier pass. Changed counts such differences. Sort is Price sorting and permutation time in ms, included in its training total.

| Data | Cell | Same | vs Tuned | Best of eight | vs eight | vs Delay | Changed | Sort |
|---|---|---|---:|---|---:|---:|---:|---:|
| usps | iid1 | False | -4.64% | Tuned | -4.64% | 19.60% | 0 | 21.12 |
| usps | iid4 | False | 20.15% | DemandRank | 2.85% | 25.16% | 0 | 22.74 |
| usps | file1 | True | 3.31% | Tuned | 3.31% | 12.77% | 0 | 20.26 |
| gas | iid1 | False | -4.05% | Tuned | -4.05% | -47.02% | 1 | 36.23 |
| gas | iid4 | False | -8.97% | DemandRank | -22.37% | -67.87% | 1 | 0.00 |
| gas | file1 | True | -1.35% | Tuned | -1.35% | -77.58% | 0 | 33.90 |

## Total training times in milliseconds

| Data | Cell | Full | Cut | Eager | Dual | Immediate | Demand | DemandRank | Tuned | Price | Delay |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| usps | iid1 | 2686.87 | 986.92 | 2447.20 | 1008.94 | 669.51 | 1021.68 | 685.28 | 493.20 | 516.10 | 641.88 |
| usps | iid4 | 772.23 | 382.02 | 621.41 | 531.65 | 355.42 | 449.32 | 347.67 | 423.00 | 337.77 | 451.31 |
| usps | file1 | 3219.70 | 1111.08 | 3076.69 | 1172.67 | 826.20 | 1110.18 | 806.01 | 574.31 | 555.31 | 636.63 |
| gas | iid1 | 3382.47 | 2258.43 | 3269.53 | 1806.38 | 1429.28 | 1911.94 | 1424.32 | 1281.28 | 1333.23 | 906.84 |
| gas | iid4 | 918.85 | 630.19 | 871.52 | 711.73 | 705.44 | 680.89 | 569.31 | 639.30 | 696.65 | 414.98 |
| gas | file1 | 3530.99 | 2135.67 | 3311.13 | 1822.85 | 1396.92 | 1442.70 | 1356.64 | 1278.05 | 1295.24 | 729.38 |

## Development cost in seconds

Trace plus replay measures dense collection and Python scoring over all 28 choices. Grid sums native clocks across all 28 configurations. Window sums its eight choices within Grid. Target sums native target-setting trials. The development wall clock also includes input draws and checks. The boundaries differ. These costs are separate from evaluation times.

| Data | Target accuracy | Required | Target | Trace plus replay | Grid | Window | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| usps | 85% | 1706/2007 | 0.757 | 2.430 | 11.323 | 2.096 | 15.486 |
| gas | 48% | 1728/3600 | 0.180 | 0.720 | 6.084 | 1.412 | 7.344 |
