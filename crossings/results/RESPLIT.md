# How much does the validation split matter?

[Exploratory plan](../RESPLIT_PLAN.md) · [Draw records](draws.jsonl) · [Original report](REPORT.md) · [Price map](MAP.md)

**0 of 256 reassignments met the original frequency rule.** Each draw splits the same 2,000 images per task into two balanced panels. A selects a fresh pair and threshold for each start. B checks that same choice. The observed study failed its criterion. These draws leave that verdict unchanged.

Counts out of 16 starts are medians with the full observed range in parentheses. The last column counts draws out of 256. The joint rule requires three cells with at least four confirmations.

| Cell | A candidates | B confirmations | Draws with ≥4 confirmations |
|---|---:|---:|---:|
| CIFAR-10 plain | 13 (8–16) | 2.5 (0–7) | 54 |
| CIFAR-10 residual | 12 (7–16) | 4 (1–8) | 192 |
| CIFAR-100 plain | 7 (2–11) | 1 (0–4) | 1 |
| CIFAR-100 residual | 6 (1–11) | 0 (0–2) | 0 |

## Fixed targets at the measured prices

Each count is out of 256. No hit means no start reached the target. Loses means a rival beat support on complete histories. Outside means support won or tied, yet misses only at the next support points could not establish that result. Both means outside on A and B in the same draw. The categories where first hits or next-support misses suffice are retained in the draw records.

| Cell | Target | No hit A | No hit B | Loses A | Loses B | Outside A | Outside B | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 20% | 0 | 0 | 47 | 55 | 0 | 0 | 0 |
| CIFAR-10 plain | 30% | 0 | 0 | 201 | 205 | 0 | 1 | 0 |
| CIFAR-10 plain | 40% | 113 | 94 | 25 | 33 | 19 | 29 | 0 |
| CIFAR-10 residual | 20% | 0 | 0 | 138 | 118 | 6 | 7 | 0 |
| CIFAR-10 residual | 30% | 0 | 0 | 195 | 209 | 6 | 2 | 0 |
| CIFAR-10 residual | 40% | 115 | 109 | 37 | 30 | 1 | 0 | 0 |
| CIFAR-100 plain | 4% | 0 | 0 | 112 | 123 | 1 | 1 | 0 |
| CIFAR-100 plain | 8% | 0 | 0 | 228 | 222 | 15 | 17 | 0 |
| CIFAR-100 plain | 12% | 254 | 252 | 0 | 0 | 0 | 0 | 0 |
| CIFAR-100 residual | 4% | 0 | 0 | 223 | 220 | 3 | 5 | 0 |
| CIFAR-100 residual | 8% | 0 | 0 | 117 | 112 | 28 | 25 | 4 |
| CIFAR-100 residual | 12% | 256 | 256 | 0 | 0 | 0 | 0 | 0 |

All reassigned panels share the same image pools and trained weights. These simulated draws describe sensitivity to assigning images within the pool. They do not increase the number of training starts. No new live timing or external replication was performed.
