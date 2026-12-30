# Does the fitted schedule carry over?

This extra diagnostic was designed during collection. It reuses the development logs. It does not change the [prespecified report](REPORT.md) or authorize new starts. [Per-fold decisions](folds.jsonl) include all fitted masks and replay charges.

## Exploratory cross-panel transfer

For each held seed we fit schedules to the other 15 seeds on panel A and score the fixed choices on the held seed’s panel B. Targets are 30% on CIFAR-10 and 8% on CIFAR-100. Entries give modeled milliseconds per detection with the number of detections out of 16 in parentheses. Each ratio divides total work, including failed starts, by total detections. ∞ denotes zero detections.

| Cell | Full log | Persist | Best period | Support | Dense | Every 2 | Every 4 | Endpoints |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR10 plain | 370.25 (16) | 370.25 (16) | 379.17 (16) | 380.25 (16) | 384.41 (16) | 358.40 (16) | 368.24 (16) | 581.20 (16) |
| CIFAR10 residual | 660.25 (16) | 660.25 (16) | 669.18 (16) | 675.55 (16) | 714.48 (16) | 699.35 (16) | 741.95 (16) | 955.02 (16) |
| CIFAR100 plain | 539.28 (16) | 551.94 (16) | 607.71 (15) | 537.57 (16) | 599.23 (16) | 588.31 (16) | 654.28 (15) | 673.93 (15) |
| CIFAR100 residual | 2,674.32 (6) | 3,221.87 (5) | 2,674.32 (6) | 2,674.32 (6) | 3,218.71 (6) | 2,902.02 (6) | 3,328.80 (5) | 3,221.87 (5) |

Full log optimizes the observed A histories. Persist assumes every success continues. Each searches all 32,768 schedules. Best period searches strides 1–16 on observed histories. Support checks every distinct first hit. Every schedule checks at zero and, if still running, at 160 updates. One interval is ten updates. Ties favor the smallest mask. With no A hits, all three optimizers fall back to endpoints and the held seed still counts.

| Cell | Full and Persist masks differ | Only Full detects | Only Persist detects | No training hit |
|---|---:|---:|---:|---:|
| CIFAR10 plain | 0 | 0 | 0 | 0 |
| CIFAR10 residual | 0 | 0 | 0 | 0 |
| CIFAR100 plain | 13 | 0 | 0 | 0 |
| CIFAR100 residual | 15 | 1 | 0 | 0 |

Each fold uses the training seeds’ median interval time and median A-check time for every method, including on B. Charging stops on the first observed hit or at the horizon. The seeds share training images and validation panels, and the folds overlap. This exploratory replay reuses the same development records. It provides no independent replication, inference or measured speedup.
