# Can a single partial check save 5% at a 55% target?

Development only. Frozen at `4dfede901ec7f98e6a920d76a6335ac34a54a96f` on Apple M1 (mps). Three starts ran through step 1,200. Each checkpoint included all five paths and a separate 1,000-image secondary check. Full collection took 270.83 s including 4.67 s warm-up and 1.06 s loading. No separate live stopping arms were run.

| Seed | Setup s | Updates s | All-in s | Final panel | Final secondary | Dense hit | Sparse hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| 931000 | 0.029 | 63.283 | 88.000 | 71.23% | 69.9% | 300 | 400 |
| 931001 | 0.028 | 59.527 | 83.304 | 72.08% | 71.5% | 300 | 400 |
| 931002 | 0.025 | 65.632 | 92.228 | 71.25% | 71.8% | 300 | 400 |

Mean path prices across all 30 checkpoints, including the post-hit observations.

- direct took 680.253 ms.
- eager_reject took 173.545 ms.
- eager_complete took 674.526 ms.
- deferred_reject took 171.135 ms.
- deferred_complete took 673.827 ms.

Each schedule uses the actual update intervals and direct timings through its own first hit or horizon. These cost reconstructions omit setup, unselected checks, auditing and the other forced paths. The model then uses the same updates with mean validation prices, leaving the model residual equal to observed training. Secondary accuracy averages all three endpoints, including misses.

| Schedule | Checks | Hits | Updates s | Direct s | s/start | s/hit | Endpoint secondary | Model s | Eager ceiling | Deferred ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 3 | 3/3 | 46.857 | 2.086 | 16.314 | 16.314 | 61.60% | 48.898 | 0.0351% | 0.0394% |
| Sparse | 3 | 3/3 | 63.083 | 2.009 | 21.697 | 21.697 | 57.77% | 65.124 | 0.0264% | 0.0296% |

**Development gate failed. Stop this variant.** Both schedules require at least two hits and a deferred gain ceiling of at least 5% per verified hit. A ceiling uses an oracle that already knows the full count. Even a high ceiling cannot establish a real speedup. These conditional calculations do not cover alternative sampling, clocks or workloads.
