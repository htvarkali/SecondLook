# Would savings survive cheaper monitoring?

**Joint sensitivity criterion not met.** Multi clears the quarter-price cost and agreement test in 2 of 4 cells. The original overall timing and integrity decision was fail. A failed original decision stays failed.

Each column reprices only the recorded validation component. A price of 25% divides those charges by four for every arm. The full price uses the original clocks against the faster of the two dense controls chosen separately for each start. That hindsight choice is a deliberately demanding sensitivity reference. It differs from the original mean control.

| Data | Network | Arm | Differences | Hits | Free | 25% | 50% | Full |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cifar10 | plain | multi | 0 | 16 | -16.4769 | 4.7844 | 15.3065 | 25.6235 |
| cifar10 | plain | one | 0 | 16 | -5.4888 | 9.1957 | 16.4549 | 23.5188 |
| cifar10 | plain | reuse | 0 | 16 | -7.0920 | 11.0321 | 19.9991 | 28.7746 |
| cifar10 | plain | pair | 0 | 16 | -16.1520 | 4.7770 | 15.1343 | 25.2864 |
| cifar10 | plain | period | 11 | 16 | — | — | — | — |
| cifar10 | plain | tail | 0 | 16 | -15.1542 | 11.8021 | 25.1532 | 38.3138 |
| cifar10 | residual | multi | 0 | 16 | -8.8942 | 12.0649 | 22.6500 | 33.3089 |
| cifar10 | residual | one | 0 | 16 | -15.9681 | 3.8928 | 13.9203 | 24.0149 |
| cifar10 | residual | reuse | 0 | 16 | -2.2337 | 18.1281 | 28.4123 | 38.7690 |
| cifar10 | residual | pair | 0 | 16 | -7.5720 | 14.4179 | 25.5251 | 36.7112 |
| cifar10 | residual | period | 2 | 16 | — | — | — | — |
| cifar10 | residual | tail | 0 | 16 | -6.9384 | 14.8210 | 25.8116 | 36.8802 |
| cifar100 | plain | multi | 0 | 16 | -28.1499 | -4.2291 | 7.6912 | 19.5770 |
| cifar100 | plain | one | 0 | 16 | -8.5502 | 9.4762 | 18.4592 | 27.4150 |
| cifar100 | plain | reuse | 0 | 16 | -10.9849 | 9.5833 | 19.8329 | 30.0528 |
| cifar100 | plain | pair | 0 | 16 | -8.9945 | 10.5993 | 20.3634 | 30.0988 |
| cifar100 | plain | period | 12 | 13 | — | — | — | — |
| cifar100 | plain | tail | 0 | 16 | -28.8666 | -0.3225 | 13.9018 | 28.0873 |
| cifar100 | residual | multi | 0 | 2 | -16.7392 | 14.8636 | 30.4244 | 45.8279 |
| cifar100 | residual | one | 0 | 2 | -10.5284 | 16.3412 | 29.5713 | 42.6678 |
| cifar100 | residual | reuse | 0 | 2 | -18.8631 | 13.9857 | 30.1599 | 46.1707 |
| cifar100 | residual | pair | 0 | 2 | -6.2981 | 22.4362 | 36.5845 | 50.5900 |
| cifar100 | residual | period | 0 | 2 | -18.9734 | 16.3794 | 33.7866 | 51.0180 |
| cifar100 | residual | tail | 0 | 2 | -18.3922 | 17.4540 | 35.1042 | 52.5761 |

Entries show percent savings in total bill per detection with every failure charged. A dash means a disagreement with either control in detection, stopping step or secondary score, or zero detections. The CSV lists exact price intervals attaining at least 5% savings. Only multi at 25% enters the new joint rule.

## How vulnerable were the observed first hits?

Expected first-hit misses under a fresh uniform reordering of these fixed binary predictions. Each sum covers the 16 dense starts in its cell and also bounds the probability of any first-hit miss there. This uses the recorded canonical dense terminal counts. It requires an unchanged training path and predictions independent of evaluation order. If the integrity audit failed, these are hypothetical binary-vector calculations only.

| Dataset | Network | Dense hits | One look | Three looks |
|---|---|---:|---:|---:|
| cifar10 | plain | 16 | 0.0249836 | 0.0270905 |
| cifar10 | residual | 16 | 0.0477944 | 0.0455018 |
| cifar100 | plain | 16 | 0.0884837 | 0.0757426 |
| cifar100 | residual | 2 | 0.0122501 | 0.00974955 |

The three order-reuse choices have identical first-hit marginals under this model. A zero sum with no dense hits is vacuous. A missed first hit may still be recovered at a later step. No distribution on future trained networks is assumed.

This exploratory accounting exercise holds timings and stops fixed. It cannot predict generalization to a smaller panel, a new task, a different accelerator or a modified training rule. It introduces no new training data, confidence interval or independent timing result.

[Method](../../../trial/TRANSFER.md) · [Source timings](../../../trial/results/REPORT.md) · [Exact intervals](probe.csv)
