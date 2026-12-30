# Sensitivity to the six balanced time blocks

This analysis was added after the experiment began. It does not change the [primary decision](results/REPORT.md). Each block covers six consecutive starts per task, with each arm in each position once. The clock includes failures. The optimized control averages the two full-check arms on each start.

| Task | Block | Control ms per attempt | Screen ms per attempt | Savings per hit in block | Savings per hit excluding block |
|---|---:|---:|---:|---:|---:|
| noisy100 | 1 | 902.14 | 808.96 | +10.33% | -5.32% |
| noisy100 | 2 | 576.35 | 705.80 | -22.46% | +2.02% |
| noisy100 | 3 | 433.25 | 456.65 | -5.40% | -1.17% |
| noisy100 | 4 | 776.08 | 717.95 | +7.49% | -3.96% |
| noisy100 | 5 | 537.15 | 540.65 | -0.65% | -1.81% |
| noisy100 | 6 | 622.72 | 681.17 | -9.38% | -0.16% |
| tiny200 | 1 | 945.34 | 925.95 | +2.05% | +10.21% |
| tiny200 | 2 | 1152.99 | 950.17 | +17.59% | +5.72% |
| tiny200 | 3 | 496.96 | 515.53 | -3.74% | +10.03% |
| tiny200 | 4 | 783.51 | 715.07 | +8.73% | +8.57% |
| tiny200 | 5 | 616.61 | 556.33 | +9.78% | +8.42% |
| tiny200 | 6 | 771.65 | 694.34 | +10.02% | +8.32% |

These blocks confound seed mix with device state. The overlapping leave-one-block estimates diagnose sensitivity to a short period. They are not independent replications or confidence bounds.
