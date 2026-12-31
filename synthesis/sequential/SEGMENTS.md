# Repeated class updates

[Protocol and policy](FOLLOWUP.md) · [Raw records](series.jsonl) · [Analysis](segment_report.py). Recreate this file with `python segment_report.py --write`. Each cell reuses an earlier panel with new matched draws. These are short head-training clocks, conditional on cached inputs and a known list of training labels.

1,728 attempts. All 812,152 checks including initial counts matched the reference according to the log. All decisions agree at the corresponding start. Compared with full-grid Block, LateBlock changed 111 of 288 outcomes and lost 0 successes.

## Planned comparisons

Positive percentages favor Segment. Intervals use 100,000 paired resamples and 99.9% coverage per contrast before considering multiplicity. Passing requires a positive lower bound, at least 3% savings and at least 20 successes. Cold recharges both feature jobs per attempt as in the [first study](REPORT.md).

| Cell | Comparator | Head % | Lower % | Upper % | Pass | Cold % |
|---|---|---:|---:|---:|---|---:|
| cifar100-18-burst | Block | 32.40 | 28.71 | 37.78 | True | 0.0266 |
| cifar100-18-burst | Winner | 33.58 | 30.51 | 37.38 | True | 0.0281 |
| cifar100-18-burst | Envelope | 36.26 | 33.42 | 40.22 | True | 0.0316 |
| cifar100-18-burst | Rank | 26.15 | 23.35 | 29.03 | True | 0.0197 |
| cifar100-18-variable | Block | 23.81 | 20.89 | 26.57 | True | 0.0195 |
| cifar100-18-variable | Winner | 25.33 | 21.55 | 29.04 | True | 0.0212 |
| cifar100-18-variable | Envelope | 28.89 | 24.59 | 33.49 | True | 0.0253 |
| cifar100-18-variable | Rank | 22.37 | 18.37 | 26.78 | True | 0.0180 |
| cifar100-18-mixed | Block | -3.46 | -15.88 | 2.84 | False | -0.0024 |
| cifar100-18-mixed | Winner | 1.00 | -8.25 | 6.86 | False | 0.0007 |
| cifar100-18-mixed | Envelope | 4.03 | -3.02 | 8.35 | False | 0.0031 |
| cifar100-18-mixed | Rank | -0.18 | -4.88 | 4.64 | False | -0.0001 |
| cifar100-50-burst | Block | 29.06 | 24.64 | 35.12 | True | 0.0299 |
| cifar100-50-burst | Winner | 27.38 | 24.30 | 30.23 | True | 0.0276 |
| cifar100-50-burst | Envelope | 27.75 | 25.36 | 29.78 | True | 0.0281 |
| cifar100-50-burst | Rank | 26.48 | 24.06 | 28.97 | True | 0.0263 |
| cifar100-50-variable | Block | 22.71 | 16.19 | 29.92 | True | 0.0216 |
| cifar100-50-variable | Winner | 25.38 | 15.68 | 42.90 | True | 0.0250 |
| cifar100-50-variable | Envelope | 19.54 | 15.56 | 23.16 | True | 0.0179 |
| cifar100-50-variable | Rank | 22.14 | 18.06 | 25.95 | True | 0.0209 |
| cifar100-50-mixed | Block | -1.26 | -3.77 | 0.70 | False | -0.0011 |
| cifar100-50-mixed | Winner | -0.05 | -1.93 | 1.43 | False | -0.0000 |
| cifar100-50-mixed | Envelope | 1.08 | -1.45 | 3.32 | False | 0.0009 |
| cifar100-50-mixed | Rank | -1.22 | -3.57 | 0.90 | False | -0.0010 |
| tiny-18-burst | Block | 47.36 | 42.85 | 50.38 | True | 0.0630 |
| tiny-18-burst | Winner | 48.65 | 44.71 | 51.12 | True | 0.0663 |
| tiny-18-burst | Envelope | 48.24 | 43.80 | 51.00 | True | 0.0653 |
| tiny-18-burst | Rank | 31.50 | 25.37 | 35.39 | True | 0.0322 |
| tiny-18-variable | Block | 45.05 | 37.37 | 55.95 | True | 0.0690 |
| tiny-18-variable | Winner | 40.58 | 33.34 | 45.31 | True | 0.0575 |
| tiny-18-variable | Envelope | 42.25 | 36.60 | 46.01 | True | 0.0616 |
| tiny-18-variable | Rank | 26.84 | 17.64 | 31.87 | True | 0.0309 |
| tiny-18-mixed | Block | -3.27 | -18.43 | 4.12 | False | -0.0040 |
| tiny-18-mixed | Winner | 1.36 | -11.11 | 12.24 | False | 0.0018 |
| tiny-18-mixed | Envelope | 5.07 | -7.63 | 13.50 | False | 0.0068 |
| tiny-18-mixed | Rank | -2.78 | -18.14 | 4.67 | False | -0.0034 |
| tiny-50-burst | Block | 45.10 | 40.03 | 54.52 | True | 0.0759 |
| tiny-50-burst | Winner | 30.02 | 26.71 | 34.51 | True | 0.0397 |
| tiny-50-burst | Envelope | 24.77 | 21.46 | 28.13 | True | 0.0304 |
| tiny-50-burst | Rank | 25.77 | 22.33 | 28.70 | True | 0.0321 |
| tiny-50-variable | Block | 33.96 | 29.94 | 39.51 | True | 0.0499 |
| tiny-50-variable | Winner | 32.99 | 30.27 | 35.99 | True | 0.0478 |
| tiny-50-variable | Envelope | 30.78 | 26.22 | 38.62 | True | 0.0432 |
| tiny-50-variable | Rank | 23.96 | 18.63 | 30.68 | True | 0.0306 |
| tiny-50-mixed | Block | 1.05 | -1.49 | 3.58 | False | 0.0012 |
| tiny-50-mixed | Winner | 4.01 | -0.24 | 15.97 | False | 0.0047 |
| tiny-50-mixed | Envelope | 2.77 | 0.11 | 6.12 | False | 0.0032 |
| tiny-50-mixed | Rank | 3.67 | -1.20 | 14.20 | False | 0.0043 |

All passed all four in 8/12 cells and the three earlier exact controls in 8/12.

Burst passed all four in 4/4 cells and the three earlier exact controls in 4/4.

Variable passed all four in 4/4 cells and the three earlier exact controls in 4/4.

Mixed passed all four in 0/4 cells and the three earlier exact controls in 0/4.

## All methods

Head milliseconds and cold seconds include failures and divide by the number of hits. Different is versus exact Block. Other columns are per-attempt means. Columns include the initial score and speculative products. Visits exclude the initial score. Initialization and bound calculation (plan) are components of the charged clock. The separate late-start comparator can return a different first checkpoint.

| Cell | Arm | Hits | Different | Lost | Head ms | Cold s | Columns | Visits | Jumps | Init ms | Plan ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cifar100-18-burst | Block | 24 | 0 | 0 | 14.390 | 17.497 | 713.3 | 546.4 | 0.00 | 6.566 | 0.000 |
| cifar100-18-burst | Winner | 24 | 0 | 0 | 14.646 | 17.497 | 713.3 | 546.4 | 0.00 | 6.470 | 0.352 |
| cifar100-18-burst | Envelope | 24 | 0 | 0 | 15.262 | 17.498 | 713.3 | 546.4 | 0.00 | 6.571 | 0.818 |
| cifar100-18-burst | Rank | 24 | 0 | 0 | 13.173 | 17.496 | 649.3 | 391.0 | 22.21 | 6.435 | 0.005 |
| cifar100-18-burst | Segment | 24 | 0 | 0 | 9.728 | 17.493 | 356.0 | 90.2 | 65.17 | 6.472 | 0.046 |
| cifar100-18-burst | LateBlock | 24 | 18 | 0 | 8.070 | 17.491 | 182.3 | 7.3 | 0.00 | 6.312 | 0.000 |
| cifar100-18-variable | Block | 24 | 0 | 0 | 14.324 | 17.497 | 644.0 | 483.5 | 0.00 | 6.573 | 0.000 |
| cifar100-18-variable | Winner | 24 | 0 | 0 | 14.615 | 17.497 | 644.0 | 483.5 | 0.00 | 6.486 | 0.370 |
| cifar100-18-variable | Envelope | 24 | 0 | 0 | 15.348 | 17.498 | 644.0 | 483.5 | 0.00 | 6.585 | 0.824 |
| cifar100-18-variable | Rank | 24 | 0 | 0 | 14.059 | 17.497 | 644.0 | 390.9 | 23.96 | 6.527 | 0.005 |
| cifar100-18-variable | Segment | 24 | 0 | 0 | 10.914 | 17.494 | 382.7 | 159.2 | 81.12 | 6.499 | 0.049 |
| cifar100-18-variable | LateBlock | 24 | 22 | 0 | 8.811 | 17.492 | 206.7 | 6.6 | 0.00 | 6.431 | 0.000 |
| cifar100-18-mixed | Block | 24 | 0 | 0 | 12.372 | 17.495 | 542.7 | 382.4 | 0.00 | 6.492 | 0.000 |
| cifar100-18-mixed | Winner | 24 | 0 | 0 | 12.929 | 17.496 | 542.7 | 382.4 | 0.00 | 6.498 | 0.357 |
| cifar100-18-mixed | Envelope | 24 | 0 | 0 | 13.336 | 17.496 | 542.7 | 382.4 | 0.00 | 6.437 | 0.808 |
| cifar100-18-mixed | Rank | 24 | 0 | 0 | 12.776 | 17.496 | 542.7 | 382.4 | 0.00 | 6.599 | 0.000 |
| cifar100-18-mixed | Segment | 24 | 0 | 0 | 12.799 | 17.496 | 542.7 | 382.4 | 0.00 | 6.744 | 0.000 |
| cifar100-18-mixed | LateBlock | 24 | 7 | 0 | 9.614 | 17.492 | 390.0 | 44.2 | 0.00 | 6.546 | 0.000 |
| cifar100-50-burst | Block | 24 | 0 | 0 | 49.482 | 48.020 | 724.0 | 557.0 | 0.00 | 26.026 | 0.000 |
| cifar100-50-burst | Winner | 24 | 0 | 0 | 48.336 | 48.019 | 640.0 | 467.9 | 0.88 | 25.689 | 0.633 |
| cifar100-50-burst | Envelope | 24 | 0 | 0 | 48.585 | 48.019 | 724.0 | 557.0 | 0.00 | 25.446 | 0.545 |
| cifar100-50-burst | Rank | 24 | 0 | 0 | 47.741 | 48.018 | 697.3 | 423.7 | 19.04 | 25.623 | 0.004 |
| cifar100-50-burst | Segment | 24 | 0 | 0 | 35.101 | 48.006 | 356.0 | 88.3 | 66.96 | 25.259 | 0.051 |
| cifar100-50-burst | LateBlock | 24 | 3 | 0 | 36.200 | 48.007 | 240.3 | 63.8 | 0.00 | 25.631 | 0.000 |
| cifar100-50-variable | Block | 24 | 0 | 0 | 45.731 | 48.016 | 585.3 | 424.7 | 0.00 | 26.822 | 0.000 |
| cifar100-50-variable | Winner | 24 | 0 | 0 | 47.368 | 48.018 | 585.3 | 424.7 | 0.00 | 25.461 | 0.344 |
| cifar100-50-variable | Envelope | 24 | 0 | 0 | 43.930 | 48.015 | 585.3 | 424.7 | 0.00 | 25.189 | 0.544 |
| cifar100-50-variable | Rank | 24 | 0 | 0 | 45.393 | 48.016 | 628.0 | 354.1 | 17.83 | 25.293 | 0.004 |
| cifar100-50-variable | Segment | 24 | 0 | 0 | 35.345 | 48.006 | 350.7 | 123.7 | 74.75 | 25.288 | 0.050 |
| cifar100-50-variable | LateBlock | 24 | 20 | 0 | 32.109 | 48.003 | 213.3 | 11.1 | 0.00 | 25.420 | 0.000 |
| cifar100-50-mixed | Block | 24 | 0 | 0 | 40.216 | 48.011 | 612.0 | 322.5 | 0.00 | 25.682 | 0.000 |
| cifar100-50-mixed | Winner | 24 | 0 | 0 | 40.704 | 48.011 | 612.0 | 322.5 | 0.00 | 25.789 | 0.353 |
| cifar100-50-mixed | Envelope | 24 | 0 | 0 | 41.167 | 48.012 | 612.0 | 322.5 | 0.00 | 25.926 | 0.568 |
| cifar100-50-mixed | Rank | 24 | 0 | 0 | 40.234 | 48.011 | 612.0 | 322.5 | 0.00 | 25.582 | 0.000 |
| cifar100-50-mixed | Segment | 24 | 0 | 0 | 40.724 | 48.011 | 612.0 | 322.5 | 0.00 | 26.054 | 0.000 |
| cifar100-50-mixed | LateBlock | 24 | 5 | 0 | 33.444 | 48.004 | 307.6 | 34.0 | 0.00 | 25.182 | 0.000 |
| tiny-18-burst | Block | 24 | 0 | 0 | 50.425 | 37.908 | 1394.7 | 1137.0 | 0.00 | 15.141 | 0.000 |
| tiny-18-burst | Winner | 24 | 0 | 0 | 51.693 | 37.909 | 1394.7 | 1137.0 | 0.00 | 15.188 | 1.160 |
| tiny-18-burst | Envelope | 24 | 0 | 0 | 51.283 | 37.909 | 1162.8 | 866.4 | 1.00 | 14.881 | 6.392 |
| tiny-18-burst | Rank | 24 | 0 | 0 | 38.749 | 37.897 | 1005.3 | 677.4 | 65.67 | 15.025 | 0.024 |
| tiny-18-burst | Segment | 24 | 0 | 0 | 26.545 | 37.884 | 573.3 | 169.3 | 138.25 | 15.334 | 0.219 |
| tiny-18-burst | LateBlock | 24 | 1 | 0 | 24.562 | 37.882 | 576.3 | 98.3 | 0.00 | 15.537 | 0.000 |
| tiny-18-variable | Block | 24 | 0 | 0 | 58.084 | 37.916 | 1304.0 | 1034.5 | 0.00 | 16.977 | 0.000 |
| tiny-18-variable | Winner | 24 | 0 | 0 | 53.710 | 37.911 | 1304.0 | 1034.5 | 0.00 | 15.085 | 1.168 |
| tiny-18-variable | Envelope | 24 | 0 | 0 | 55.262 | 37.913 | 1304.0 | 1034.5 | 0.00 | 15.717 | 3.432 |
| tiny-18-variable | Rank | 24 | 0 | 0 | 43.626 | 37.901 | 1026.7 | 734.3 | 73.83 | 15.844 | 0.028 |
| tiny-18-variable | Segment | 24 | 0 | 0 | 31.915 | 37.890 | 621.3 | 292.8 | 183.75 | 15.829 | 0.284 |
| tiny-18-variable | LateBlock | 24 | 14 | 0 | 24.830 | 37.883 | 528.0 | 49.6 | 0.00 | 16.093 | 0.000 |
| tiny-18-mixed | Block | 24 | 0 | 0 | 46.751 | 37.905 | 1080.0 | 827.5 | 0.00 | 15.023 | 0.000 |
| tiny-18-mixed | Winner | 24 | 0 | 0 | 48.945 | 37.907 | 1080.0 | 827.5 | 0.00 | 15.387 | 1.229 |
| tiny-18-mixed | Envelope | 24 | 0 | 0 | 50.858 | 37.909 | 1080.0 | 827.5 | 0.00 | 15.583 | 3.433 |
| tiny-18-mixed | Rank | 24 | 0 | 0 | 46.976 | 37.905 | 1080.0 | 827.5 | 0.00 | 15.289 | 0.000 |
| tiny-18-mixed | Segment | 24 | 0 | 0 | 48.281 | 37.906 | 1080.0 | 827.5 | 0.00 | 15.402 | 0.000 |
| tiny-18-mixed | LateBlock | 24 | 1 | 0 | 27.233 | 37.885 | 608.3 | 149.6 | 0.00 | 15.331 | 0.000 |
| tiny-50-burst | Block | 24 | 0 | 0 | 156.081 | 92.726 | 1442.7 | 1180.9 | 0.00 | 55.094 | 0.000 |
| tiny-50-burst | Winner | 24 | 0 | 0 | 122.441 | 92.693 | 704.6 | 343.8 | 4.83 | 56.612 | 7.032 |
| tiny-50-burst | Envelope | 24 | 0 | 0 | 113.895 | 92.684 | 625.8 | 241.9 | 4.00 | 55.638 | 9.609 |
| tiny-50-burst | Rank | 24 | 0 | 0 | 115.425 | 92.686 | 994.7 | 674.0 | 72.42 | 54.924 | 0.027 |
| tiny-50-burst | Segment | 24 | 0 | 0 | 85.682 | 92.656 | 584.0 | 164.5 | 145.21 | 55.938 | 0.238 |
| tiny-50-burst | LateBlock | 24 | 1 | 0 | 79.795 | 92.650 | 520.7 | 116.2 | 0.00 | 55.905 | 0.000 |
| tiny-50-variable | Block | 24 | 0 | 0 | 136.195 | 92.706 | 1208.0 | 947.2 | 0.00 | 57.694 | 0.000 |
| tiny-50-variable | Winner | 24 | 0 | 0 | 134.223 | 92.704 | 1038.2 | 715.7 | 1.96 | 55.945 | 3.583 |
| tiny-50-variable | Envelope | 24 | 0 | 0 | 129.941 | 92.700 | 844.5 | 475.6 | 3.04 | 57.962 | 8.112 |
| tiny-50-variable | Rank | 24 | 0 | 0 | 118.281 | 92.688 | 968.0 | 660.2 | 70.46 | 57.095 | 0.028 |
| tiny-50-variable | Segment | 24 | 0 | 0 | 89.940 | 92.660 | 621.3 | 263.5 | 170.42 | 55.339 | 0.265 |
| tiny-50-variable | LateBlock | 24 | 18 | 0 | 77.595 | 92.648 | 432.0 | 21.2 | 0.00 | 59.736 | 0.000 |
| tiny-50-mixed | Block | 24 | 0 | 0 | 105.126 | 92.675 | 1032.0 | 711.8 | 0.00 | 54.989 | 0.000 |
| tiny-50-mixed | Winner | 24 | 0 | 0 | 108.366 | 92.679 | 1032.0 | 711.8 | 0.00 | 57.455 | 1.196 |
| tiny-50-mixed | Envelope | 24 | 0 | 0 | 106.986 | 92.677 | 1032.0 | 711.8 | 0.00 | 54.950 | 2.229 |
| tiny-50-mixed | Rank | 24 | 0 | 0 | 107.980 | 92.678 | 1032.0 | 711.8 | 0.00 | 55.762 | 0.000 |
| tiny-50-mixed | Segment | 24 | 0 | 0 | 104.019 | 92.674 | 1032.0 | 711.8 | 0.00 | 54.505 | 0.000 |
| tiny-50-mixed | LateBlock | 24 | 1 | 0 | 84.595 | 92.655 | 706.8 | 193.1 | 0.00 | 55.113 | 0.000 |
