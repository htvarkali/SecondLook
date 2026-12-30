# Does bypassing the probe reduce elapsed training time?

Each task uses 64 paired starts per policy. Total elapsed time includes failures. Divide that total by all solves to obtain milliseconds per solve. Secondary accuracy averages only solved attempts. Setup costs are reported separately. Positive reductions mean Certified took less time per solve. A dash marks an undefined estimate or a suppressed interval.

## Letter

| Policy | Solves | Buys | Forced stop | Forced keep | Total ms | ms/solve | Secondary accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continue | 44 | 0 | 0 | 0 | 2618.878 | 59.520 | 0.668 |
| Fixed | 44 | 0 | 0 | 0 | 2625.072 | 59.661 | 0.668 |
| Cheap | 36 | 0 | 0 | 0 | 2343.015 | 65.084 | 0.669 |
| Wait | 42 | 0 | 0 | 0 | 2580.415 | 61.438 | 0.668 |
| WaitAll | 42 | 0 | 0 | 0 | 2633.678 | 62.707 | 0.668 |
| Control | 36 | 32 | 0 | 0 | 2507.948 | 69.665 | 0.669 |
| Selective | 39 | 32 | 0 | 0 | 2619.848 | 67.176 | 0.668 |
| Certified | 39 | 31 | 0 | 1 | 2618.544 | 67.142 | 0.668 |

### Certified relative to each alternative

| Reference | Reduction (%) | 95% paired percentiles (%) | Undefined resamples |
|---|---:|---:|---:|
| Continue | -12.806 | -21.530 to -7.395 | 0 |
| Fixed | -12.540 | -21.441 to -7.201 | 0 |
| Cheap | -3.163 | -11.776 to 4.868 | 0 |
| Wait | -9.284 | -18.926 to -2.063 | 0 |
| WaitAll | -7.073 | -16.554 to 0.076 | 0 |
| Control | 3.622 | -2.151 to 10.164 | 0 |
| Selective | 0.050 | -1.759 to 1.697 | 0 |

Selective spent 63.419 ms on probes and paid predictions. Removing all of that time for free would leave 65.549 ms per solve if every other recorded component stayed fixed. This is an accounting floor for that trace. Certified spent 1.622 ms on verification.

Development took 14547.183 ms, fitting 451.632 ms, shared compilation 32.831 ms and additional filter compilation 8.426 ms.
At the observed mean saving of 0.0204 ms per start, the extra compilation would break even after 414 starts.

## Isolet

| Policy | Solves | Buys | Forced stop | Forced keep | Total ms | ms/solve | Secondary accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continue | 43 | 0 | 0 | 0 | 3759.157 | 87.422 | 0.913 |
| Fixed | 43 | 0 | 0 | 0 | 3794.411 | 88.242 | 0.913 |
| Cheap | 42 | 0 | 0 | 0 | 3743.231 | 89.125 | 0.913 |
| Wait | 42 | 0 | 0 | 0 | 3734.866 | 88.925 | 0.913 |
| WaitAll | 42 | 0 | 0 | 0 | 3724.708 | 88.684 | 0.913 |
| Control | 43 | 28 | 0 | 0 | 3806.059 | 88.513 | 0.913 |
| Selective | 42 | 28 | 0 | 0 | 3776.481 | 89.916 | 0.913 |
| Certified | 42 | 6 | 0 | 22 | 3736.320 | 88.960 | 0.913 |

### Certified relative to each alternative

| Reference | Reduction (%) | 95% paired percentiles (%) | Undefined resamples |
|---|---:|---:|---:|
| Continue | -1.759 | -6.555 to 3.229 | 0 |
| Fixed | -0.814 | -5.694 to 4.311 | 0 |
| Cheap | 0.185 | -4.373 to 4.936 | 0 |
| Wait | -0.039 | -2.873 to 3.507 | 0 |
| WaitAll | -0.312 | -3.212 to 3.293 | 0 |
| Control | -0.505 | -4.070 to 2.059 | 0 |
| Selective | 1.063 | -1.085 to 2.989 | 0 |

Selective spent 99.855 ms on probes and paid predictions. Removing all of that time for free would leave 87.539 ms per solve if every other recorded component stayed fixed. This is an accounting floor for that trace. Certified spent 1.407 ms on verification.

Development took 19713.912 ms, fitting 496.993 ms, shared compilation 29.382 ms and additional filter compilation 6.990 ms.
At the observed mean saving of 0.6275 ms per start, the extra compilation would break even after 12 starts.

## Scope

The percentage is 100 × (1 − Certified ms per solve / reference ms per solve). Each of 4,000 bootstrap draws resamples entire seed blocks within each task, using NumPy default_rng seeds 810026 for Letter and 810027 for ISOLET. All policies share the same draw. The interval uses the 2.5th and 97.5th percentiles. One or more draws with zero solves on either side suppress the entire interval.

These are descriptive comparisons conditional on one machine, partition and fitted policy per task. The intervals do not adjust for multiple comparisons, model fitting, shared system load or drift. Break-even assumes the observed saving persists and counts only the additional filter compilation against Selective. It does not establish a deployment speedup.

[Time components](summary.csv) · [All contrasts](contrasts.csv)
