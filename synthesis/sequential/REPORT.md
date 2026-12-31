# Frozen-feature first crossings

Regenerate with `python analysis7.py --write` in this directory. See [design](PROTOCOL.md), [frozen choices](pilot.json) and [attempts](results.jsonl). All times refer to this machine. Positive savings favor Envelope. Late starts solve a relaxed problem and can report a later checkpoint.

864 attempts, 308,525 checked counts including the initial states and zero logged discrepancies against the cached full trajectory. The eight development searches together took 22.39 s after feature extraction. Tuning is a one-time cost outside the per-attempt clock.

## Primary comparisons

Paired savings in time per success, 50,000 draws of 18 matched starts. 99.85% percentile intervals rounded outward by quantile index. A regime wins only if it passes both controls. Cold adds the recorded cost of both extraction jobs to each attempt, including development images and duplicate startup.

| Cell | Envelope vs | Head % | Lower % | Upper % | Pass | Cold % |
|---|---|---:|---:|---:|---|---:|
| cifar100-18-mixed | Block | -9.09 | -22.32 | 0.20 | False | -0.0077 |
| cifar100-18-mixed | Winner | -8.35 | -29.83 | 3.24 | False | -0.0071 |
| cifar100-18-mixed | LateBlock | 6.81 | -10.09 | 24.98 | False | 0.0048 |
| cifar100-18-mixed | LateWinner | 1.13 | -7.61 | 9.78 | False | 0.0007 |
| cifar100-18-burst | Block | -5.93 | -18.43 | 1.04 | False | -0.0052 |
| cifar100-18-burst | Winner | -3.73 | -16.56 | 3.77 | False | -0.0033 |
| cifar100-18-burst | LateBlock | 1.53 | -7.21 | 12.13 | False | 0.0008 |
| cifar100-18-burst | LateWinner | -2.62 | -14.35 | 4.63 | False | -0.0013 |
| cifar100-50-mixed | Block | -0.54 | -17.91 | 15.98 | False | -0.0005 |
| cifar100-50-mixed | Winner | -5.37 | -19.58 | 6.44 | False | -0.0050 |
| cifar100-50-mixed | LateBlock | -3.69 | -19.13 | 9.80 | False | -0.0029 |
| cifar100-50-mixed | LateWinner | -7.98 | -21.24 | -1.12 | False | -0.0060 |
| cifar100-50-burst | Block | -6.85 | -17.50 | 2.24 | False | -0.0077 |
| cifar100-50-burst | Winner | -4.90 | -12.96 | 1.88 | False | -0.0056 |
| cifar100-50-burst | LateBlock | 5.29 | -8.41 | 21.97 | False | 0.0048 |
| cifar100-50-burst | LateWinner | 3.63 | -6.83 | 16.89 | False | 0.0032 |
| tiny-18-mixed | Block | -13.96 | -39.30 | -5.49 | False | -0.0166 |
| tiny-18-mixed | Winner | -9.63 | -34.09 | -0.50 | False | -0.0119 |
| tiny-18-mixed | LateBlock | -8.43 | -11.44 | -5.91 | False | -0.0057 |
| tiny-18-mixed | LateWinner | -2.98 | -8.18 | 1.93 | False | -0.0021 |
| tiny-18-burst | Block | 5.04 | -3.78 | 26.57 | False | 0.0071 |
| tiny-18-burst | Winner | 0.62 | -1.11 | 2.53 | False | 0.0008 |
| tiny-18-burst | LateBlock | -8.21 | -10.86 | -5.27 | False | -0.0051 |
| tiny-18-burst | LateWinner | -1.86 | -5.93 | 3.49 | False | -0.0012 |
| tiny-50-mixed | Block | -3.02 | -6.67 | -0.59 | False | -0.0034 |
| tiny-50-mixed | Winner | -2.48 | -8.14 | 1.30 | False | -0.0028 |
| tiny-50-mixed | LateBlock | -1.60 | -3.21 | -0.22 | False | -0.0014 |
| tiny-50-mixed | LateWinner | -0.50 | -1.99 | 0.96 | False | -0.0005 |
| tiny-50-burst | Block | 19.33 | 4.84 | 24.48 | True | 0.0293 |
| tiny-50-burst | Winner | 9.24 | -12.48 | 25.98 | False | 0.0125 |
| tiny-50-burst | LateBlock | -3.83 | -6.24 | -0.99 | False | -0.0031 |
| tiny-50-burst | LateWinner | -1.07 | -3.97 | 1.51 | False | -0.0009 |

## Forecast transfer

Signed error is observed minus forecast in percentage points against the frozen comparator. Best control uses evaluation timings for description only. Correct compares the two 3% point decisions. Pass both adds uncertainty and both controls.

| Cell | Comparator | Best control | Forecast % | Observed % | Error | Correct | Pass both |
|---|---|---|---:|---:|---:|---|---|
| cifar100-18-mixed | Winner | Block | -3.24 | -8.35 | -5.11 | True | False |
| cifar100-18-mixed | LateBlock | LateWinner | -78.46 | 6.81 | 85.28 | False | False |
| cifar100-18-burst | Winner | Block | 4.91 | -3.73 | -8.64 | False | False |
| cifar100-18-burst | LateBlock | LateWinner | 2.53 | 1.53 | -1.00 | True | False |
| cifar100-50-mixed | Winner | Winner | 3.98 | -5.37 | -9.35 | False | False |
| cifar100-50-mixed | LateBlock | LateWinner | -1.92 | -3.69 | -1.77 | True | False |
| cifar100-50-burst | Winner | Block | -1.18 | -4.90 | -3.73 | True | False |
| cifar100-50-burst | LateBlock | LateWinner | -12.72 | 5.29 | 18.02 | False | False |
| tiny-18-mixed | Winner | Block | -2.21 | -9.63 | -7.42 | True | False |
| tiny-18-mixed | LateWinner | LateBlock | -1.14 | -2.98 | -1.84 | True | False |
| tiny-18-burst | Block | Winner | -8.94 | 5.04 | 13.98 | False | False |
| tiny-18-burst | LateWinner | LateBlock | -9.86 | -1.86 | 8.00 | True | False |
| tiny-50-mixed | Block | Block | -2.27 | -3.02 | -0.75 | True | False |
| tiny-50-mixed | LateWinner | LateBlock | -3.29 | -0.50 | 2.78 | True | False |
| tiny-50-burst | Winner | Winner | 5.04 | 9.24 | 4.21 | True | False |
| tiny-50-burst | LateWinner | LateBlock | -5.16 | -1.07 | 4.10 | True | False |

Envelope passed both in 0/8. Recommendations correct in 5/8. Mean absolute error 6.65 percentage points.

LateEnvelope passed both in 0/8. Recommendations correct in 6/8. Mean absolute error 15.35 percentage points.

## All methods

Costs divide all attempt time by successes. Different is the number of outcomes different from full-grid Block, lost counts a full-grid success ending in failure. The remaining five columns are per-attempt means. Columns include initial scores and speculation. Visits exclude the initial score. Planning measures expiry calculations. Initialization and planning are included in the head bill.

| Cell | Arm | Hits | Different | Lost | Head ms | Cold s | Columns | Visits | Jumps | Init ms | Plan ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cifar100-18-mixed | Block | 18 | 0 | 0 | 14.791 | 17.498 | 569.3 | 414.1 | 0.00 | 6.752 | 0.000 |
| cifar100-18-mixed | Winner | 18 | 0 | 0 | 14.892 | 17.498 | 569.3 | 414.1 | 0.00 | 7.044 | 0.358 |
| cifar100-18-mixed | Envelope | 18 | 0 | 0 | 16.136 | 17.499 | 569.3 | 414.1 | 0.00 | 7.217 | 0.828 |
| cifar100-18-mixed | LateBlock | 18 | 4 | 0 | 12.221 | 17.495 | 397.2 | 70.4 | 0.00 | 7.704 | 0.000 |
| cifar100-18-mixed | LateWinner | 18 | 4 | 0 | 11.519 | 17.494 | 397.2 | 70.4 | 0.00 | 7.384 | 0.294 |
| cifar100-18-mixed | LateEnvelope | 18 | 4 | 0 | 11.388 | 17.494 | 397.2 | 70.4 | 0.00 | 7.317 | 0.433 |
| cifar100-18-burst | Block | 18 | 0 | 0 | 15.213 | 17.498 | 718.7 | 561.4 | 0.00 | 6.717 | 0.000 |
| cifar100-18-burst | Winner | 18 | 0 | 0 | 15.537 | 17.498 | 718.7 | 561.4 | 0.00 | 6.677 | 0.354 |
| cifar100-18-burst | Envelope | 18 | 0 | 0 | 16.116 | 17.499 | 718.7 | 561.4 | 0.00 | 6.715 | 0.824 |
| cifar100-18-burst | LateBlock | 18 | 11 | 0 | 9.309 | 17.492 | 196.1 | 16.6 | 0.00 | 7.002 | 0.000 |
| cifar100-18-burst | LateWinner | 18 | 11 | 0 | 8.933 | 17.492 | 196.1 | 16.6 | 0.00 | 6.745 | 0.133 |
| cifar100-18-burst | LateEnvelope | 18 | 11 | 0 | 9.167 | 17.492 | 196.1 | 16.6 | 0.00 | 6.743 | 0.221 |
| cifar100-50-mixed | Block | 18 | 0 | 0 | 46.795 | 48.018 | 597.8 | 329.7 | 0.00 | 29.248 | 0.000 |
| cifar100-50-mixed | Winner | 18 | 0 | 0 | 44.650 | 48.015 | 597.8 | 329.7 | 0.00 | 27.636 | 0.366 |
| cifar100-50-mixed | Envelope | 18 | 0 | 0 | 47.049 | 48.018 | 597.8 | 329.7 | 0.00 | 29.379 | 0.582 |
| cifar100-50-mixed | LateBlock | 18 | 5 | 0 | 37.875 | 48.009 | 295.1 | 44.4 | 0.00 | 28.454 | 0.000 |
| cifar100-50-mixed | LateWinner | 18 | 5 | 0 | 36.369 | 48.007 | 295.1 | 44.4 | 0.00 | 27.082 | 0.264 |
| cifar100-50-mixed | LateEnvelope | 18 | 5 | 0 | 39.273 | 48.010 | 295.1 | 44.4 | 0.00 | 29.490 | 0.280 |
| cifar100-50-burst | Block | 18 | 0 | 0 | 53.633 | 48.024 | 732.9 | 560.1 | 0.00 | 28.020 | 0.000 |
| cifar100-50-burst | Winner | 18 | 0 | 0 | 54.631 | 48.025 | 613.6 | 443.7 | 1.17 | 28.264 | 0.786 |
| cifar100-50-burst | Envelope | 18 | 0 | 0 | 57.310 | 48.028 | 732.9 | 560.1 | 0.00 | 28.074 | 0.558 |
| cifar100-50-burst | LateBlock | 18 | 2 | 0 | 43.564 | 48.014 | 237.7 | 65.7 | 0.00 | 29.951 | 0.000 |
| cifar100-50-burst | LateWinner | 18 | 2 | 0 | 42.810 | 48.014 | 237.7 | 65.7 | 0.00 | 29.414 | 0.327 |
| cifar100-50-burst | LateEnvelope | 18 | 2 | 0 | 41.257 | 48.012 | 228.7 | 54.9 | 0.33 | 28.386 | 0.546 |
| tiny-18-mixed | Block | 18 | 0 | 0 | 45.123 | 37.903 | 1053.3 | 794.3 | 0.00 | 14.986 | 0.000 |
| tiny-18-mixed | Winner | 18 | 0 | 0 | 46.904 | 37.905 | 1053.3 | 794.3 | 0.00 | 15.104 | 1.181 |
| tiny-18-mixed | Envelope | 18 | 0 | 0 | 51.421 | 37.909 | 1053.3 | 794.3 | 0.00 | 17.805 | 3.372 |
| tiny-18-mixed | LateBlock | 18 | 0 | 0 | 25.595 | 37.883 | 586.9 | 115.3 | 0.00 | 14.961 | 0.000 |
| tiny-18-mixed | LateWinner | 18 | 0 | 0 | 26.949 | 37.885 | 586.9 | 115.3 | 0.00 | 15.241 | 1.187 |
| tiny-18-mixed | LateEnvelope | 18 | 0 | 0 | 27.753 | 37.886 | 586.9 | 115.3 | 0.00 | 15.186 | 2.105 |
| tiny-18-burst | Block | 18 | 0 | 0 | 53.274 | 37.911 | 1373.3 | 1118.3 | 0.00 | 14.870 | 0.000 |
| tiny-18-burst | Winner | 18 | 0 | 0 | 50.905 | 37.909 | 1373.3 | 1118.3 | 0.00 | 14.966 | 1.158 |
| tiny-18-burst | Envelope | 18 | 0 | 0 | 50.587 | 37.908 | 1150.2 | 863.2 | 0.94 | 14.831 | 6.237 |
| tiny-18-burst | LateBlock | 18 | 2 | 0 | 23.474 | 37.881 | 558.6 | 81.4 | 0.00 | 15.070 | 0.000 |
| tiny-18-burst | LateWinner | 18 | 2 | 0 | 24.937 | 37.883 | 558.6 | 81.4 | 0.00 | 15.456 | 1.052 |
| tiny-18-burst | LateEnvelope | 18 | 2 | 0 | 25.401 | 37.883 | 558.6 | 81.4 | 0.00 | 15.029 | 2.052 |
| tiny-50-mixed | Block | 18 | 0 | 0 | 103.805 | 92.674 | 1039.1 | 744.3 | 0.00 | 54.027 | 0.000 |
| tiny-50-mixed | Winner | 18 | 0 | 0 | 104.349 | 92.675 | 1039.1 | 744.3 | 0.00 | 53.768 | 1.195 |
| tiny-50-mixed | Envelope | 18 | 0 | 0 | 106.936 | 92.677 | 1039.1 | 744.3 | 0.00 | 54.453 | 2.228 |
| tiny-50-mixed | LateBlock | 18 | 0 | 0 | 83.010 | 92.653 | 700.1 | 225.3 | 0.00 | 53.873 | 0.000 |
| tiny-50-mixed | LateWinner | 18 | 0 | 0 | 83.920 | 92.654 | 700.1 | 225.3 | 0.00 | 53.813 | 1.216 |
| tiny-50-mixed | LateEnvelope | 18 | 0 | 0 | 84.341 | 92.655 | 700.1 | 225.3 | 0.00 | 53.888 | 1.509 |
| tiny-50-burst | Block | 18 | 0 | 0 | 140.685 | 92.711 | 1444.4 | 1174.3 | 0.00 | 53.399 | 0.000 |
| tiny-50-burst | Winner | 18 | 0 | 0 | 125.058 | 92.695 | 695.4 | 325.7 | 4.89 | 53.990 | 7.170 |
| tiny-50-burst | Envelope | 18 | 0 | 0 | 113.496 | 92.684 | 593.7 | 222.7 | 4.11 | 54.762 | 9.797 |
| tiny-50-burst | LateBlock | 18 | 0 | 0 | 76.135 | 92.646 | 504.7 | 109.3 | 0.00 | 54.162 | 0.000 |
| tiny-50-burst | LateWinner | 18 | 0 | 0 | 78.218 | 92.648 | 504.7 | 109.3 | 0.00 | 54.747 | 1.238 |
| tiny-50-burst | LateEnvelope | 18 | 0 | 0 | 79.051 | 92.649 | 504.7 | 109.3 | 0.00 | 54.899 | 1.588 |
