# Same validation decisions, different setup costs

We timed 24 paired campaigns of eight starts per strategy on each of two fixed panels. There were 384 fresh initializations and 4,608 timed attempts. All twelve arms used the same seed and batch stream within each matched start. This [new design](PROTOCOL.md) transferred the [previous policies](../cache/development/freeze.json) without refitting. The earlier results were known. Repeated attempts share data and hardware.

| Prespecified test | Fashion | KMNIST | Both |
| --- | ---: | ---: | ---: |
| Equivalent implementation versus Legacy | Pass | Pass | Pass |
| Method versus Full and Uniform | Pass | Fail | Fail |
| Method versus every competing strategy | Fail | Fail | Fail |
| Late Margin versus three delayed controls | Fail | Fail | Fail |

Legacy uses the original arbitrary-precision arithmetic for Margin. All other hypergeometric screens use the [bounded integer implementation](CUTOFF.md) with exact fallback. Full and Late have no tables. No arm gets free tables. Preparation includes permutation, physical packing and boundary computation. Training includes both initial starts, even if they supply no usable rankings. The process held the data in memory. Common input loading, software compilation (0.30 s), library loading, offline development and audit logging are outside campaign time. The training metric is a sum of charged clock intervals divided by verified hits, including failed starts. The [earlier study](../cache/REPORT.md) reports development costs separately.

The native audit compared 345,100 entries across 160 distinct tables with arbitrary-precision Python. All matched. Accelerated Margin and Legacy had identical cached scores, stop decisions, observed predictions, chunks and hits throughout.

The method test requires at least 144 Full successes, identical overlapping predictions and first hits across all common-grid strategies, and at least 3% estimated savings with positive lower interval limits against both main controls. The strongest test adds every remaining strategy, including the delayed ones. The systems test instead compares identical decisions with different table implementations. The later-grid test compares Late Margin to all three other late strategies with later-grid agreement. None of the late strategies protects checkpoints before its start.

## Fashion-MNIST

Each row has 192 attempts. First counts the exact first qualifying checkpoint on the original grid. Strict ms charges every attempt but credits only those first hits. Late Δ counts differences from exhaustive validation on the later grid for the four delayed strategies. Bit Δ counts disagreements on observed items. False rejects count passing checkpoints discarded by a screen.

| Strategy | Hits | First | Delayed | Lost | Late Δ | Bit Δ | False rejects | ms/hit | Strict ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 192 | 192 | 0 | 0 | – | 0 | 0 | 88.02 | 88.02 |
| Uniform | 192 | 192 | 0 | 0 | – | 0 | 0 | 77.01 | 77.01 |
| Votes | 192 | 192 | 0 | 0 | – | 0 | 0 | 76.83 | 76.83 |
| Union | 192 | 192 | 0 | 0 | – | 0 | 0 | 76.48 | 76.48 |
| Bet | 192 | 192 | 0 | 0 | – | 0 | 0 | 83.33 | 83.33 |
| Single | 192 | 192 | 0 | 0 | – | 0 | 0 | 76.96 | 76.96 |
| Margin | 192 | 192 | 0 | 0 | – | 0 | 0 | 73.78 | 73.78 |
| Legacy | 192 | 192 | 0 | 0 | – | 0 | 0 | 83.29 | 83.29 |
| Late | 192 | 61 | 131 | 0 | 0 | 0 | 0 | 66.20 | 208.36 |
| Late Uniform | 192 | 61 | 131 | 0 | 0 | 0 | 0 | 68.32 | 215.04 |
| Late Single | 192 | 61 | 131 | 0 | 0 | 0 | 0 | 68.51 | 215.62 |
| Late Margin | 192 | 61 | 131 | 0 | 0 | 0 | 0 | 67.69 | 213.06 |

### Paired savings in percent

Positive values favor the named primary method. Each contrast uses the ratio of total times per verified hit. Intervals use 20,000 paired resamples of 24 campaigns. B1 and B2 use twelve campaigns each. Omitted counts undefined resamples for eventual and strict comparisons, respectively. Intervals are conditional on these panels and this machine, with no familywise correction across arms.

| Margin vs | Saving | 97.5% interval | B1 | B2 | Strict | Strict interval | Omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 16.18 | [9.39, 25.98] | 11.93 | 19.89 | 16.18 | [9.39, 25.98] | 0 / 0 |
| Uniform | 4.19 | [0.24, 8.67] | 3.99 | 4.38 | 4.19 | [0.24, 8.67] | 0 / 0 |
| Votes | 3.97 | [−0.74, 9.82] | −0.26 | 7.70 | 3.97 | [−0.74, 9.82] | 0 / 0 |
| Union | 3.54 | [−0.06, 7.25] | 0.81 | 6.02 | 3.54 | [−0.06, 7.25] | 0 / 0 |
| Bet | 11.46 | [8.39, 14.66] | 11.61 | 11.31 | 11.46 | [8.39, 14.66] | 0 / 0 |
| Single | 4.14 | [−1.31, 11.10] | 1.15 | 6.85 | 4.14 | [−1.31, 11.10] | 0 / 0 |
| Legacy | 11.42 | [8.52, 14.34] | 11.38 | 11.47 | 11.42 | [8.52, 14.34] | 0 / 0 |
| Late | −11.45 | [−15.52, −7.78] | −12.76 | −10.23 | 64.59 | [56.67, 72.91] | 0 / 0 |
| Late Uniform | −7.99 | [−12.50, −2.91] | −8.15 | −7.84 | 65.69 | [58.09, 73.67] | 0 / 0 |
| Late Single | −7.70 | [−11.76, −2.62] | −10.23 | −5.37 | 65.78 | [58.64, 73.45] | 0 / 0 |
| Late Margin | −9.00 | [−13.30, −4.54] | −10.44 | −7.65 | 65.37 | [57.65, 73.51] | 0 / 0 |

| Late Margin vs | Saving | 97.5% interval | B1 | B2 | Strict | Strict interval | Omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Late | −2.25 | [−6.90, 2.43] | −2.10 | −2.40 | −2.25 | [−6.90, 2.43] | 0 / 0 |
| Late Uniform | 0.92 | [−3.92, 5.70] | 2.07 | −0.18 | 0.92 | [−3.92, 5.70] | 0 / 0 |
| Late Single | 1.19 | [−4.21, 7.91] | 0.18 | 2.12 | 1.19 | [−4.21, 7.91] | 0 / 0 |

### Where the time went

All clock columns are milliseconds per verified hit. Initial and second packs include applicable tables. Extract and Rank count score recovery and policy specialization. Items counts validation examples across all attempted starts per verified hit. Rounding can affect sums.

| Strategy | Model setup | Training | Validation | Initial pack | Extract | Rank | Second pack | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1.06 | 56.06 | 30.89 | 0.00 | 0.00 | 0.00 | 0.00 | 66496 |
| Uniform | 1.01 | 51.34 | 23.64 | 1.02 | 0.00 | 0.00 | 0.00 | 46741 |
| Votes | 1.00 | 52.26 | 21.20 | 1.12 | 0.01 | 0.14 | 1.11 | 41600 |
| Union | 1.02 | 51.94 | 21.25 | 1.03 | 0.01 | 0.14 | 1.10 | 41483 |
| Bet | 0.99 | 50.37 | 29.93 | 1.01 | 0.01 | 0.01 | 1.00 | 45931 |
| Single | 1.00 | 52.65 | 20.62 | 1.07 | 0.08 | 0.45 | 1.08 | 41269 |
| Margin | 0.99 | 50.26 | 19.86 | 1.07 | 0.08 | 0.39 | 1.12 | 39776 |
| Legacy | 1.01 | 51.36 | 19.92 | 5.51 | 0.08 | 0.39 | 5.02 | 39776 |
| Late | 1.01 | 54.53 | 10.65 | 0.00 | 0.00 | 0.00 | 0.00 | 23488 |
| Late Uniform | 0.99 | 56.02 | 10.27 | 1.03 | 0.00 | 0.00 | 0.00 | 20523 |
| Late Single | 1.00 | 55.53 | 9.41 | 1.01 | 0.08 | 0.40 | 1.06 | 19248 |
| Late Margin | 0.99 | 54.80 | 9.27 | 1.06 | 0.08 | 0.39 | 1.10 | 18549 |

### Exploratory cost sensitivity

Positive entries are milliseconds saved by Margin per verified hit. The last column excludes model setup and training. It separates an accounting contribution without rescaling the gate. Holding training constant is only a useful counterfactual when the same updates were performed.

| Margin vs | Observed | Training and model | Preparation | Validation | Prep plus validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy | 9.52 | 1.12 | 8.33 | 0.06 | 8.40 |
| Full | 14.24 | 5.87 | −2.67 | 11.03 | 8.37 |
| Uniform | 3.23 | 1.09 | −1.64 | 3.78 | 2.14 |
| Single | 3.18 | 2.41 | 0.02 | 0.76 | 0.78 |
| Votes | 3.05 | 2.00 | −0.30 | 1.34 | 1.05 |
| Late | −7.58 | 4.29 | −2.67 | −9.21 | −11.87 |

The one-time compiler bill was 300 ms with Apple Clang 21.0.0. At observed mean rates, 4 eight-start campaigns would cover that cost versus Legacy. Against Full, charging the entire multi-policy development bill of 16796.97 ms plus compilation to Margin alone gives a break-even count of 151 campaigns. This stress test deliberately charges Margin for fitting competing methods too. It uses equal expected output at the observed yield and ignores uncertainty, future drift and any continued maintenance cost. It is an extrapolation, independent of the original timing gate.

## KMNIST

Each row has 192 attempts. First counts the exact first qualifying checkpoint on the original grid. Strict ms charges every attempt but credits only those first hits. Late Δ counts differences from exhaustive validation on the later grid for the four delayed strategies. Bit Δ counts disagreements on observed items. False rejects count passing checkpoints discarded by a screen.

| Strategy | Hits | First | Delayed | Lost | Late Δ | Bit Δ | False rejects | ms/hit | Strict ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 192 | 192 | 0 | 0 | – | 0 | 0 | 125.63 | 125.63 |
| Uniform | 192 | 192 | 0 | 0 | – | 0 | 0 | 110.26 | 110.26 |
| Votes | 192 | 192 | 0 | 0 | – | 0 | 0 | 106.92 | 106.92 |
| Union | 192 | 191 | 1 | 0 | – | 0 | 1 | 107.38 | 107.94 |
| Bet | 192 | 192 | 0 | 0 | – | 0 | 0 | 118.74 | 118.74 |
| Single | 192 | 192 | 0 | 0 | – | 0 | 0 | 106.75 | 106.75 |
| Margin | 192 | 192 | 0 | 0 | – | 0 | 0 | 105.43 | 105.43 |
| Legacy | 192 | 192 | 0 | 0 | – | 0 | 0 | 112.60 | 112.60 |
| Late | 192 | 95 | 97 | 0 | 0 | 0 | 0 | 87.18 | 176.19 |
| Late Uniform | 192 | 95 | 97 | 0 | 0 | 0 | 0 | 89.76 | 181.40 |
| Late Single | 192 | 95 | 97 | 0 | 0 | 0 | 0 | 90.12 | 182.14 |
| Late Margin | 192 | 95 | 97 | 0 | 0 | 0 | 0 | 87.20 | 176.23 |

### Paired savings in percent

Positive values favor the named primary method. Each contrast uses the ratio of total times per verified hit. Intervals use 20,000 paired resamples of 24 campaigns. B1 and B2 use twelve campaigns each. Omitted counts undefined resamples for eventual and strict comparisons, respectively. Intervals are conditional on these panels and this machine, with no familywise correction across arms.

| Margin vs | Saving | 97.5% interval | B1 | B2 | Strict | Strict interval | Omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 16.08 | [14.45, 17.70] | 17.13 | 15.04 | 16.08 | [14.45, 17.70] | 0 / 0 |
| Uniform | 4.38 | [2.32, 6.37] | 4.64 | 4.14 | 4.38 | [2.32, 6.37] | 0 / 0 |
| Votes | 1.40 | [−0.89, 3.37] | 1.33 | 1.47 | 1.40 | [−0.89, 3.37] | 0 / 0 |
| Union | 1.82 | [−0.39, 4.17] | 1.61 | 2.02 | 2.33 | [0.17, 4.59] | 0 / 0 |
| Bet | 11.21 | [9.71, 12.72] | 11.11 | 11.31 | 11.21 | [9.71, 12.72] | 0 / 0 |
| Single | 1.24 | [−1.34, 4.09] | 1.13 | 1.35 | 1.24 | [−1.34, 4.09] | 0 / 0 |
| Legacy | 6.37 | [3.47, 9.96] | 6.46 | 6.29 | 6.37 | [3.47, 9.96] | 0 / 0 |
| Late | −20.93 | [−24.71, −16.97] | −19.53 | −22.32 | 40.16 | [31.19, 48.36] | 0 / 0 |
| Late Uniform | −17.46 | [−22.00, −11.48] | −16.66 | −18.23 | 41.88 | [32.95, 49.93] | 0 / 0 |
| Late Single | −16.98 | [−23.12, −9.04] | −17.91 | −16.09 | 42.12 | [32.41, 50.58] | 0 / 0 |
| Late Margin | −20.90 | [−23.88, −17.85] | −18.67 | −23.13 | 40.18 | [30.86, 48.59] | 0 / 0 |

| Late Margin vs | Saving | 97.5% interval | B1 | B2 | Strict | Strict interval | Omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Late | −0.03 | [−3.03, 2.96] | −0.72 | 0.66 | −0.03 | [−3.03, 2.96] | 0 / 0 |
| Late Uniform | 2.85 | [−0.45, 7.39] | 1.69 | 3.98 | 2.85 | [−0.45, 7.39] | 0 / 0 |
| Late Single | 3.25 | [−1.24, 9.59] | 0.64 | 5.71 | 3.25 | [−1.24, 9.59] | 0 / 0 |

### Where the time went

All clock columns are milliseconds per verified hit. Initial and second packs include applicable tables. Extract and Rank count score recovery and policy specialization. Items counts validation examples across all attempted starts per verified hit. Rounding can affect sums.

| Strategy | Model setup | Training | Validation | Initial pack | Extract | Rank | Second pack | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1.14 | 71.35 | 53.14 | 0.00 | 0.00 | 0.00 | 0.00 | 92928 |
| Uniform | 1.11 | 70.61 | 37.52 | 1.01 | 0.00 | 0.00 | 0.00 | 61152 |
| Votes | 1.10 | 69.64 | 33.88 | 1.08 | 0.01 | 0.13 | 1.08 | 55317 |
| Union | 1.11 | 70.64 | 33.42 | 0.99 | 0.01 | 0.14 | 1.07 | 53877 |
| Bet | 1.11 | 70.33 | 45.28 | 1.00 | 0.01 | 0.01 | 1.00 | 59776 |
| Single | 1.12 | 70.80 | 32.31 | 0.99 | 0.09 | 0.40 | 1.05 | 53504 |
| Margin | 1.11 | 69.89 | 31.83 | 1.02 | 0.08 | 0.40 | 1.09 | 51339 |
| Legacy | 1.12 | 71.03 | 31.76 | 4.20 | 0.08 | 0.39 | 4.00 | 51339 |
| Late | 1.13 | 72.15 | 13.90 | 0.00 | 0.00 | 0.00 | 0.00 | 24192 |
| Late Uniform | 1.11 | 74.23 | 13.41 | 1.01 | 0.00 | 0.00 | 0.00 | 21648 |
| Late Single | 1.13 | 74.44 | 11.85 | 1.00 | 0.10 | 0.45 | 1.16 | 19680 |
| Late Margin | 1.09 | 71.47 | 12.09 | 1.01 | 0.08 | 0.39 | 1.06 | 19765 |

### Exploratory cost sensitivity

Positive entries are milliseconds saved by Margin per verified hit. The last column excludes model setup and training. It separates an accounting contribution without rescaling the gate. Holding training constant is only a useful counterfactual when the same updates were performed.

| Margin vs | Observed | Training and model | Preparation | Validation | Prep plus validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy | 7.17 | 1.16 | 6.09 | −0.07 | 6.02 |
| Full | 20.20 | 1.49 | −2.59 | 21.31 | 18.71 |
| Uniform | 4.83 | 0.73 | −1.59 | 5.69 | 4.10 |
| Single | 1.32 | 0.92 | −0.07 | 0.48 | 0.41 |
| Votes | 1.50 | −0.26 | −0.28 | 2.04 | 1.76 |
| Late | −18.25 | 2.28 | −2.59 | −17.94 | −20.53 |

The one-time compiler bill was 300 ms with Apple Clang 21.0.0. At observed mean rates, 6 eight-start campaigns would cover that cost versus Legacy. Against Full, charging the entire multi-policy development bill of 14608.05 ms plus compilation to Margin alone gives a break-even count of 93 campaigns. This stress test deliberately charges Margin for fitting competing methods too. It uses equal expected output at the observed yield and ignores uncertainty, future drift and any continued maintenance cost. It is an extrapolation, independent of the original timing gate.

## Scope and reproduction

The [design commit](https://github.com/htvarkali/SecondLook/commit/89e7a875c237424773d9d5de92a4b493cee41c12) preceded the [session](results/session.json). The [manifest](results/complete.json) binds all 576 campaign records and the [audit](analyze_fast.py) produces the [summary](summary.json). Run the [reproduction instructions](../cache/README.md) to rebuild this table. Portable replay can check recorded outcomes without the timed binary. It cannot attest the identity of that binary. The original library hash is in the session. Later policies inherited settings chosen on the common grid. The results cannot rank every possible schedule, and a same-panel retest cannot establish transfer to a new device or data source.
