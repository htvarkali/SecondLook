# Does moving current errors forward save training time?

[Design](PROTOCOL.md) · [Frozen policies](development/freeze.json) · [Linux run](https://github.com/htvarkali/SecondLook/actions/runs/52935323813) · [Raw records](results) · [Reproduce](README.md)

Move pays for a full check, sorts by margin, then promotes the smallest set of observed errors sufficient for rejection after each failed screen. It must see them again to reject. Fixed keeps the initial order. Both scan the entire panel to certify success.

| Host | Model | Fastest per hit | Fastest per first | Eligible | Full + Uniform | All controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | Pooled | Late Move | Move | yes | yes | no |
| M1 | Two segments | Late Move | Move | yes | yes | no |
| Linux | Pooled | Late | Fixed | yes | yes | no |
| Linux | Two segments | Schedule | Fixed | yes | yes | no |

Move passed the Full and Uniform comparison in **4/4** cells and the all-control comparison in **0/4**. Transfer requires four of four. The fastest columns are descriptive minima among nine arms. A win requires the preselected Move to save at least 3% and have a positive lower interval endpoint against each required competitor, with at least 14 Full hits, zero observed prediction differences or invalid acceptances and no first-hit changes by Move or Fixed.

## Pilot choices

The development session took 25.6 seconds from opening its receipt to sealing its choices, including warm-up, fitting and recording. This one-time research cost is separate from the deployment clocks. Policies were chosen on M1 and transferred unchanged. Each target used eight development trajectories.

| Model | Parameters | Target / 12,288 | Accuracy | Late starts | Subset updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 2,105,988 | 10995 | 89.48% | 120 | 120, 136 |
| Two segments | 3,187,460 | 10981 | 89.36% | 120 | 120, 128, 136 |

## Reading the tables

Time is total charged time divided by successes. Each cell has 18 matched starts per arm in two blocks. Failed starts stay in the numerator. First credits the original full-grid crossing only. Late counts later successes, Lost counts original hits never recovered, Delay sums extra updates to later hits. Wrong counts erroneous early rejections, Flips counts observed prediction differences from the full panel, and Invalid counts unverified acceptances. Items are examples scored.

Components are milliseconds per verified success. Setup includes the table share. Order includes margin computation, sorting, initial packing or promotion. Indexed reads during validation are charged to Check. Training includes the tail of a failed sparse schedule. Loading, warm-up, audit and storage are excluded. Only the last column of the time table uses the strict denominator.

Positive percentages favor the first named arm. Intervals are paired 98.75% percentiles over 20,000 matched draws. Undefined counts draws with zero hits on either side, excluded from the endpoints. A dash marks an undefined value. Intervals condition on this panel, device and table charges. They do not cover all competitors simultaneously. Both hosts share the same seeds. The 648 attempts represent 36 model-seed pairs, each run under nine rules on two CPUs.

## M1 · arm64

Darwin arm64, Python 3.12.4, PyTorch 2.16.0, NumPy 2.6.0. Start 2026-12-31T08:57:43.158928+00:00.

### M1 · Pooled

Table construction in ms, split across 18 starts. Margin 8.51, Single 4.12, Uniform 13.72.

| Arm | Hits | First | Late | Lost | Delay | Wrong | Flips | Invalid | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 82602.67 |
| Late | 18 | 3 | 15 | 0 | 216 | 0 | 0 | 0 | 15018.67 |
| Schedule | 18 | 1 | 17 | 0 | 248 | 0 | 0 | 0 | 15018.67 |
| Uniform | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 65536.00 |
| Single | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 45283.56 |
| Margin | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 46478.22 |
| Fixed | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 36181.33 |
| Move | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 36010.67 |
| Late Move | 18 | 3 | 15 | 0 | 216 | 0 | 0 | 0 | 15018.67 |

| Arm | Setup | Train | Check | Order | ms/hit | ms/first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 45.53 | 155.45 | 70.94 | 0.01 | 271.93 | 271.93 |
| Late | 45.14 | 170.05 | 13.10 | 0.00 | 228.30 | 1369.79 |
| Schedule | 45.30 | 171.41 | 19.67 | 0.00 | 236.39 | 4254.93 |
| Uniform | 46.59 | 161.49 | 62.04 | 0.74 | 270.86 | 270.86 |
| Single | 45.35 | 154.11 | 40.46 | 1.83 | 241.76 | 241.76 |
| Margin | 46.22 | 153.87 | 40.41 | 1.91 | 242.41 | 242.41 |
| Fixed | 45.78 | 154.41 | 30.48 | 1.70 | 232.37 | 232.37 |
| Move | 45.19 | 152.83 | 32.23 | 1.45 | 231.70 | 231.70 |
| Late Move | 45.42 | 165.16 | 13.37 | 0.25 | 224.20 | 1345.19 |

#### Credit any verified hit

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 14.80 | 11.81 | 18.42 | 15.02 | 14.59 | 0 |
| Move vs Late | -1.49 | -8.96 | 5.28 | 0.25 | -3.15 | 0 |
| Move vs Schedule | 1.98 | -13.33 | 17.21 | 0.19 | 3.58 | 0 |
| Move vs Uniform | 14.46 | 8.87 | 22.25 | 16.45 | 12.53 | 0 |
| Move vs Single | 4.16 | -4.39 | 11.72 | 2.14 | 5.96 | 0 |
| Move vs Margin | 4.42 | -2.80 | 12.39 | 4.89 | 3.98 | 0 |
| Move vs Fixed | 0.29 | -2.79 | 3.75 | 0.55 | 0.05 | 0 |
| Move vs Late Move | -3.34 | -13.35 | 4.34 | -2.33 | -4.30 | 0 |
| Late Move vs Late | 1.80 | -3.51 | 6.75 | 2.53 | 1.10 | 0 |
| Late Move vs Schedule | 5.16 | -4.01 | 18.00 | 2.46 | 7.56 | 0 |

#### Credit the original first hit only

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 14.80 | 11.81 | 18.42 | 15.02 | 14.59 | 0 |
| Move vs Late | 83.09 | 57.03 | 94.70 | 88.92 | 77.08 | 717 |
| Move vs Schedule | 94.55 | 74.73 | 95.26 | 88.91 | — | 7192 |
| Move vs Uniform | 14.46 | 8.87 | 22.25 | 16.45 | 12.53 | 0 |
| Move vs Single | 4.16 | -4.39 | 11.72 | 2.14 | 5.96 | 0 |
| Move vs Margin | 4.42 | -2.80 | 12.39 | 4.89 | 3.98 | 0 |
| Move vs Fixed | 0.29 | -2.79 | 3.75 | 0.55 | 0.05 | 0 |
| Move vs Late Move | 82.78 | 54.67 | 94.63 | 88.63 | 76.82 | 717 |
| Late Move vs Late | 1.80 | -3.46 | 6.76 | 2.53 | 1.10 | 717 |
| Late Move vs Schedule | 68.39 | -3.25 | 86.45 | 2.46 | — | 7192 |

### M1 · Two segments

Table construction in ms, split across 18 starts. Margin 13.18, Single 4.17, Uniform 13.87.

| Arm | Hits | First | Late | Lost | Delay | Wrong | Flips | Invalid | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 81920.00 |
| Late | 18 | 5 | 13 | 0 | 208 | 0 | 0 | 0 | 13653.33 |
| Schedule | 18 | 5 | 13 | 0 | 208 | 0 | 0 | 0 | 13653.33 |
| Uniform | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 63146.67 |
| Single | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 46421.33 |
| Margin | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 48981.33 |
| Fixed | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 37262.22 |
| Move | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 37376.00 |
| Late Move | 18 | 5 | 13 | 0 | 208 | 0 | 0 | 0 | 13653.33 |

| Arm | Setup | Train | Check | Order | ms/hit | ms/first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 69.71 | 238.32 | 113.83 | 0.01 | 421.87 | 421.87 |
| Late | 67.88 | 263.92 | 19.25 | 0.00 | 351.05 | 1263.76 |
| Schedule | 68.36 | 264.86 | 22.09 | 0.00 | 355.31 | 1279.12 |
| Uniform | 68.40 | 227.24 | 88.33 | 0.50 | 384.47 | 384.47 |
| Single | 67.55 | 223.66 | 63.88 | 1.75 | 356.84 | 356.84 |
| Margin | 67.76 | 230.01 | 68.24 | 1.75 | 367.76 | 367.76 |
| Fixed | 68.14 | 239.15 | 55.01 | 1.47 | 363.78 | 363.78 |
| Move | 67.35 | 224.77 | 53.84 | 1.37 | 347.33 | 347.33 |
| Late Move | 67.44 | 256.86 | 19.07 | 0.13 | 343.49 | 1236.57 |

#### Credit any verified hit

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 17.67 | 10.50 | 24.12 | 15.29 | 19.89 | 0 |
| Move vs Late | 1.06 | -5.90 | 7.74 | -0.77 | 2.79 | 0 |
| Move vs Schedule | 2.24 | -2.96 | 6.92 | 1.90 | 2.59 | 0 |
| Move vs Uniform | 9.66 | 3.19 | 15.63 | 5.09 | 13.76 | 0 |
| Move vs Single | 2.66 | -2.03 | 6.64 | 1.60 | 3.69 | 0 |
| Move vs Margin | 5.55 | 1.67 | 9.14 | 4.67 | 6.42 | 0 |
| Move vs Fixed | 4.52 | -1.38 | 9.95 | 3.95 | 5.08 | 0 |
| Move vs Late Move | -1.12 | -8.22 | 5.51 | 2.85 | -5.37 | 0 |
| Late Move vs Late | 2.15 | -3.97 | 10.08 | -3.72 | 7.75 | 0 |
| Late Move vs Schedule | 3.33 | -4.46 | 10.46 | -0.98 | 7.56 | 0 |

#### Credit the original first hit only

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 17.67 | 10.50 | 24.12 | 15.29 | 19.89 | 0 |
| Move vs Late | 72.52 | 43.34 | 94.66 | 77.61 | 67.60 | 64 |
| Move vs Schedule | 72.85 | 45.15 | 94.65 | 78.20 | 67.53 | 64 |
| Move vs Uniform | 9.66 | 3.19 | 15.63 | 5.09 | 13.76 | 0 |
| Move vs Single | 2.66 | -2.03 | 6.64 | 1.60 | 3.69 | 0 |
| Move vs Margin | 5.55 | 1.67 | 9.14 | 4.67 | 6.42 | 0 |
| Move vs Fixed | 4.52 | -1.38 | 9.95 | 3.95 | 5.08 | 0 |
| Move vs Late Move | 71.91 | 42.02 | 94.57 | 78.41 | 64.88 | 64 |
| Late Move vs Late | 2.15 | -3.97 | 10.08 | -3.72 | 7.75 | 64 |
| Late Move vs Schedule | 3.33 | -4.47 | 10.46 | -0.98 | 7.56 | 64 |

## Linux · AMD EPYC 7763 64-Core Processor

Linux x86_64, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.6.0. Start 2026-12-31T08:57:47.738235+00:00.

### Linux · Pooled

Table construction in ms, split across 18 starts. Margin 7.58, Single 3.68, Uniform 12.13.

| Arm | Hits | First | Late | Lost | Delay | Wrong | Flips | Invalid | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 82602.67 |
| Late | 18 | 3 | 15 | 0 | 216 | 0 | 0 | 0 | 15018.67 |
| Schedule | 18 | 1 | 17 | 0 | 248 | 0 | 0 | 0 | 15018.67 |
| Uniform | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 65536.00 |
| Single | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 45283.56 |
| Margin | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 46478.22 |
| Fixed | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 36181.33 |
| Move | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 36010.67 |
| Late Move | 18 | 3 | 15 | 0 | 216 | 0 | 0 | 0 | 15018.67 |

| Arm | Setup | Train | Check | Order | ms/hit | ms/first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 18.77 | 205.13 | 100.76 | 0.02 | 324.68 | 324.68 |
| Late | 18.88 | 223.54 | 18.16 | 0.00 | 260.58 | 1563.46 |
| Schedule | 19.15 | 226.42 | 18.14 | 0.00 | 263.71 | 4746.80 |
| Uniform | 19.44 | 202.94 | 78.48 | 0.61 | 301.47 | 301.47 |
| Single | 19.24 | 201.65 | 54.34 | 2.36 | 277.58 | 277.58 |
| Margin | 19.20 | 202.68 | 56.83 | 2.36 | 281.08 | 281.08 |
| Fixed | 18.82 | 202.67 | 44.28 | 2.02 | 267.79 | 267.79 |
| Move | 18.81 | 202.37 | 45.74 | 1.94 | 268.85 | 268.85 |
| Late Move | 18.98 | 222.92 | 18.56 | 0.36 | 260.82 | 1564.93 |

#### Credit any verified hit

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 17.19 | 15.69 | 18.74 | 16.28 | 18.04 | 0 |
| Move vs Late | -3.18 | -6.98 | 0.84 | -1.56 | -4.76 | 0 |
| Move vs Schedule | -1.95 | -5.75 | 2.29 | -1.34 | -2.53 | 0 |
| Move vs Uniform | 10.82 | 9.01 | 13.02 | 9.73 | 11.83 | 0 |
| Move vs Single | 3.14 | 2.18 | 4.15 | 3.41 | 2.89 | 0 |
| Move vs Margin | 4.35 | 2.51 | 6.39 | 4.88 | 3.84 | 0 |
| Move vs Fixed | -0.40 | -1.01 | 0.22 | -0.45 | -0.35 | 0 |
| Move vs Late Move | -3.08 | -6.48 | 0.63 | -2.02 | -4.10 | 0 |
| Late Move vs Late | -0.09 | -0.78 | 0.74 | 0.45 | -0.63 | 0 |
| Late Move vs Schedule | 1.10 | 0.04 | 2.18 | 0.67 | 1.51 | 0 |

#### Credit the original first hit only

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 17.19 | 15.69 | 18.74 | 16.28 | 18.04 | 0 |
| Move vs Late | 82.80 | 57.88 | 94.46 | 88.72 | 76.72 | 717 |
| Move vs Schedule | 94.34 | 76.60 | 94.53 | 88.74 | — | 7192 |
| Move vs Uniform | 10.82 | 9.01 | 13.02 | 9.73 | 11.83 | 0 |
| Move vs Single | 3.14 | 2.18 | 4.15 | 3.41 | 2.89 | 0 |
| Move vs Margin | 4.35 | 2.51 | 6.39 | 4.88 | 3.84 | 0 |
| Move vs Fixed | -0.40 | -1.01 | 0.22 | -0.45 | -0.35 | 0 |
| Move vs Late Move | 82.82 | 58.14 | 94.45 | 88.66 | 76.87 | 717 |
| Late Move vs Late | -0.09 | -0.78 | 0.72 | 0.45 | -0.63 | 717 |
| Late Move vs Schedule | 67.03 | 0.09 | 83.66 | 0.67 | — | 7192 |

### Linux · Two segments

Table construction in ms, split across 18 starts. Margin 11.61, Single 3.77, Uniform 12.20.

| Arm | Hits | First | Late | Lost | Delay | Wrong | Flips | Invalid | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 81920.00 |
| Late | 18 | 5 | 13 | 0 | 208 | 0 | 0 | 0 | 13653.33 |
| Schedule | 18 | 5 | 13 | 0 | 208 | 0 | 0 | 0 | 13653.33 |
| Uniform | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 63317.33 |
| Single | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 47786.67 |
| Margin | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 49664.00 |
| Fixed | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 37603.56 |
| Move | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 37774.22 |
| Late Move | 18 | 5 | 13 | 0 | 208 | 0 | 0 | 0 | 13653.33 |

| Arm | Setup | Train | Check | Order | ms/hit | ms/first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 27.62 | 289.62 | 184.93 | 0.02 | 502.18 | 502.18 |
| Late | 27.55 | 312.34 | 31.13 | 0.00 | 371.02 | 1335.66 |
| Schedule | 27.44 | 312.22 | 30.78 | 0.00 | 370.44 | 1333.59 |
| Uniform | 28.31 | 286.97 | 140.90 | 0.64 | 456.82 | 456.82 |
| Single | 27.88 | 287.50 | 109.35 | 2.41 | 427.15 | 427.15 |
| Margin | 28.29 | 287.98 | 112.73 | 2.39 | 431.39 | 431.39 |
| Fixed | 28.27 | 284.56 | 86.96 | 2.06 | 401.85 | 401.85 |
| Move | 28.15 | 285.60 | 87.69 | 1.95 | 403.39 | 403.39 |
| Late Move | 27.75 | 313.33 | 30.99 | 0.18 | 372.25 | 1340.10 |

#### Credit any verified hit

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 19.67 | 17.77 | 21.16 | 20.24 | 19.11 | 0 |
| Move vs Late | -8.73 | -15.02 | -2.17 | -8.20 | -9.25 | 0 |
| Move vs Schedule | -8.89 | -15.16 | -2.37 | -8.51 | -9.27 | 0 |
| Move vs Uniform | 11.70 | 8.31 | 14.29 | 10.97 | 12.40 | 0 |
| Move vs Single | 5.56 | 4.52 | 6.64 | 4.77 | 6.33 | 0 |
| Move vs Margin | 6.49 | 5.47 | 7.91 | 6.18 | 6.80 | 0 |
| Move vs Fixed | -0.38 | -1.48 | 0.71 | 0.22 | -0.98 | 0 |
| Move vs Late Move | -8.36 | -14.36 | -2.05 | -7.88 | -8.85 | 0 |
| Late Move vs Late | -0.33 | -1.11 | 0.39 | -0.30 | -0.36 | 0 |
| Late Move vs Schedule | -0.49 | -1.21 | 0.23 | -0.59 | -0.39 | 0 |

#### Credit the original first hit only

| First vs second | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Move vs Full | 19.67 | 17.77 | 21.16 | 20.24 | 19.11 | 0 |
| Move vs Late | 69.80 | 36.60 | 94.22 | 75.96 | 63.58 | 64 |
| Move vs Schedule | 69.75 | 36.53 | 94.21 | 75.89 | 63.58 | 64 |
| Move vs Uniform | 11.70 | 8.31 | 14.29 | 10.97 | 12.40 | 0 |
| Move vs Single | 5.56 | 4.52 | 6.64 | 4.77 | 6.33 | 0 |
| Move vs Margin | 6.49 | 5.47 | 7.91 | 6.18 | 6.80 | 0 |
| Move vs Fixed | -0.38 | -1.48 | 0.71 | 0.22 | -0.98 | 0 |
| Move vs Late Move | 69.90 | 36.98 | 94.22 | 76.03 | 63.72 | 64 |
| Late Move vs Late | -0.33 | -1.11 | 0.38 | -0.30 | -0.36 | 64 |
| Late Move vs Schedule | -0.49 | -1.21 | 0.23 | -0.59 | -0.39 | 64 |
