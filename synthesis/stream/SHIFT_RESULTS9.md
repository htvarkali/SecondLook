# Restoring a missed ranking

See the [protocol](SHIFT9.md) and [fixed configurations](shift-lock9.json). Shift moves a missed sort to the first eligible check. Its saving is relative to Delay. Lower uses the 0.05/6 paired bootstrap quantile. Hits count starts that passed under delayed eligibility. Gas stride four has identical Shift and Delay policies.

| Data | Cell | Saving | Lower | Hits | Qualifies |
|---|---|---:|---:|---:|---|
| usps | iid1 | 41.18% | 37.05% | 20 | True |
| usps | iid4 | 36.92% | 27.18% | 15 | True |
| usps | file1 | 39.55% | 35.67% | 16 | True |
| gas | iid1 | 29.66% | 26.61% | 3 | False |
| gas | iid4 | -1.68% | -9.99% | 2 | False |
| gas | file1 | 12.02% | 7.66% | 2 | False |

## Different eligibility

Price savings are relative to the fastest of three delayed alternatives. Changed counts differences between the first and delayed answers. Each comparison uses all 24 paired starts.

| Data | Cell | First hits | Later-rule hits | Changed | Fastest delayed | Price savings |
|---|---|---:|---:|---:|---|---:|
| usps | iid1 | 20 | 20 | 0 | LatePrice | -44.21% |
| usps | iid4 | 15 | 15 | 0 | LatePrice | -40.89% |
| usps | file1 | 16 | 16 | 0 | Shift | -47.78% |
| gas | iid1 | 3 | 3 | 0 | Shift | -118.42% |
| gas | iid4 | 2 | 2 | 0 | Delay | -64.86% |
| gas | file1 | 2 | 2 | 0 | LatePrice | -98.02% |

## Training time including ranking in milliseconds

| Data | Cell | Price | Tuned | Delay | Shift | LatePrice |
|---|---|---:|---:|---:|---:|---:|
| usps | iid1 | 571.60 | 572.18 | 692.54 | 407.35 | 396.36 |
| usps | iid4 | 371.05 | 483.08 | 484.03 | 305.31 | 263.36 |
| usps | file1 | 533.23 | 529.71 | 596.94 | 360.83 | 384.75 |
| gas | iid1 | 1478.39 | 1386.00 | 962.32 | 676.85 | 700.54 |
| gas | iid4 | 720.03 | 689.56 | 436.74 | 444.07 | 470.49 |
| gas | file1 | 1318.23 | 1346.34 | 772.89 | 679.96 | 665.69 |

## Sorting and permutation alone in milliseconds

| Data | Cell | Price | Tuned | Delay | Shift | LatePrice |
|---|---|---:|---:|---:|---:|---:|
| usps | iid1 | 22.90 | 22.67 | 0.00 | 23.90 | 21.83 |
| usps | iid4 | 25.62 | 0.00 | 0.00 | 15.72 | 24.53 |
| usps | file1 | 19.73 | 20.85 | 0.00 | 22.82 | 23.40 |
| gas | iid1 | 35.81 | 32.01 | 0.00 | 31.89 | 29.73 |
| gas | iid4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gas | file1 | 32.77 | 33.64 | 0.00 | 32.57 | 29.27 |
