# Timing late validation on two image tasks

**1 of 2 tasks passed the timing and fidelity criteria.** The joint claim also requires a separate integrity audit. All failed starts count. The primary reference averages tail and twin times and detections within each seed. A disagreement in success, stop or secondary count with either control blocks a pass.

Each task requires at least eight tail detections, at least 5% lower screen wall time per solve, a positive lower interval endpoint and an absolute deviation of total tail time divided by total twin time from one of at most 10%. Charging the same development cost once per arm is descriptive only.

Time per solve divides total wall time by total detections. Savings are 100 × (1 − screen cost / reference cost). A dash means undefined. Each task uses 20,000 paired bootstrap draws of 16 starts. Undefined savings draws count as −∞. The central intervals use ordered values 250 and 19,750. The two primary intervals use a Bonferroni adjustment. All other comparisons are exploratory. The few starts, shared images and possible clock drift limit interpretation.

## noisy100

**Criteria failed** · at least five pct, positive lower.

Total tail time relative to twin differed by -2.848%. The sensitivity analysis adds 12,212.480 ms to each 16-start arm. Wall time includes setup, training, validation and other timed work. The two accuracy columns give secondary accuracy on all starts and on solves.

| Arm | Solves | Wall ms | Setup ms | Update ms | Validation ms | ms/solve | With calibration | All % | Solved % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tail | 16 | 10,833.155 | 118.766 | 8,358.591 | 2,354.533 | 677.072 | 1,440.352 | 8.250 | 8.250 |
| twin | 16 | 11,150.718 | 115.942 | 8,616.222 | 2,417.322 | 696.920 | 1,460.200 | 8.250 | 8.250 |
| screen | 16 | 10,457.257 | 224.074 | 8,014.934 | 2,217.075 | 653.579 | 1,416.859 | 8.250 | 8.250 |
| stride | 16 | 10,246.364 | 102.092 | 8,232.943 | 1,910.075 | 640.398 | 1,403.678 | 8.381 | 8.381 |

| Arm | Updates | Checks | Images |
|---|---:|---:|---:|
| tail | 2580 | 50 | 300000 |
| twin | 2580 | 50 | 300000 |
| screen | 2580 | 50 | 271008 |
| stride | 2740 | 41 | 246000 |

### Screen against each reference

Positive savings favor screen. Median Δ is screen minus reference wall time per start. Invalid counts retain all resamples with zero detections in either arm.

| Reference | ms/solve | Saved % | 97.5% interval | Median Δ ms | Invalid | Saved % with calibration |
|---|---:|---:|---:|---:|---:|---:|
| average | 686.996 | 4.864 | [-8.280, 16.604] | 5.772 | 0 | 2.304 |
| tail | 677.072 | 3.470 | [-7.431, 13.229] | -17.276 | 0 | 1.631 |
| twin | 696.920 | 6.219 | [-11.568, 22.705] | 2.186 | 0 | 2.968 |
| stride | 640.398 | -2.058 | [-10.388, 5.962] | 11.988 | 0 | -0.939 |

### Paired outcomes

Lost and gained are unique successes of the second and first arms respectively. Delays, earlier hits and secondary Δ use common successes. Changed stops and changed secondary counts use all starts.

| Pair | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| twin vs tail | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0.000 |
| screen vs tail | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0.000 |
| stride vs tail | 0 | 0 | 16 | 10 | 0 | 10 | 10 | 0.131 |
| screen vs twin | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0.000 |
| screen vs stride | 0 | 0 | 16 | 0 | 10 | 10 | 10 | -0.131 |

## tiny200

**Timing and fidelity criteria met.**

Total tail time relative to twin differed by -1.810%. The sensitivity analysis adds 13,135.632 ms to each 16-start arm. Wall time includes setup, training, validation and other timed work. The two accuracy columns give secondary accuracy on all starts and on solves.

| Arm | Solves | Wall ms | Setup ms | Update ms | Validation ms | ms/solve | With calibration | All % | Solved % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tail | 15 | 13,535.200 | 89.206 | 7,851.259 | 5,593.256 | 902.347 | 1,778.056 | 1.919 | 1.897 |
| twin | 15 | 13,784.726 | 120.205 | 8,175.678 | 5,487.399 | 918.982 | 1,794.691 | 1.919 | 1.897 |
| screen | 15 | 12,772.582 | 196.728 | 8,067.683 | 4,506.735 | 851.505 | 1,727.214 | 1.919 | 1.897 |
| stride | 15 | 11,650.973 | 119.000 | 8,089.755 | 3,440.792 | 776.732 | 1,652.440 | 2.019 | 2.003 |

| Arm | Updates | Checks | Images |
|---|---:|---:|---:|
| tail | 2540 | 110 | 660000 |
| twin | 2540 | 110 | 660000 |
| screen | 2540 | 110 | 519872 |
| stride | 2660 | 69 | 414000 |

### Screen against each reference

Positive savings favor screen. Median Δ is screen minus reference wall time per start. Invalid counts retain all resamples with zero detections in either arm.

| Reference | ms/solve | Saved % | 97.5% interval | Median Δ ms | Invalid | Saved % with calibration |
|---|---:|---:|---:|---:|---:|---:|
| average | 910.664 | 6.496 | [0.476, 12.065] | -25.741 | 0 | 3.312 |
| tail | 902.347 | 5.634 | [-0.979, 10.713] | -19.859 | 0 | 2.859 |
| twin | 918.982 | 7.343 | [0.217, 14.821] | -44.956 | 0 | 3.760 |
| stride | 776.732 | -9.627 | [-19.730, 1.166] | 41.155 | 0 | -4.525 |

### Paired outcomes

Lost and gained are unique successes of the second and first arms respectively. Delays, earlier hits and secondary Δ use common successes. Changed stops and changed secondary counts use all starts.

| Pair | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| twin vs tail | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0.000 |
| screen vs tail | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0.000 |
| stride vs tail | 0 | 0 | 15 | 6 | 0 | 6 | 5 | 0.107 |
| screen vs twin | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0.000 |
| screen vs stride | 0 | 0 | 15 | 0 | 6 | 6 | 5 | -0.107 |

## Joint decision and integrity

**Joint decision under the [protocol](../PROTOCOL.md) — fail.** Compared 3,046,880 overlapping correctness indicators. Found 0 conflicts and 0 terminal screen misses. Repeated comparisons include end-of-run audits. They are neither independent samples nor a comparison of every model logit.

## Frozen settings

| Task | Target out of 6,000 | First step | Prefix | Reject at or below |
|---|---:|---:|---:|---:|
| noisy100 | 486 | 140 | 3584 | 265 |
| tiny200 | 117 | 100 | 3584 | 57 |

## Shared expenses

| Phase | Session s | Load s | Warm-up s | Fit s |
|---|---:|---:|---:|---:|
| develop | 34.76120 | 5.14097 | 4.18738 | 0.03189 |
| test | 115.78668 | 7.28975 | 4.26473 | 0.00000 |

The development fit includes prefix search. Charge the entire displayed fit time separately to screening as a conservative incremental cost across the two tasks. The session clock also includes extra integrity checks and writing raw observations. Only timed attempts enter the primary ratio.

## Interpretation limits

The 1% risk limit is per first qualifying late-grid check under fixed order-invariant predictions. It gives no simultaneous 1% guarantee over 32 seeds. Earlier hits before monitoring starts remain unobserved. Stride can skip checks. All claims concern monitoring small, low targets for one CNN and device on fixed image panels. Neither faster optimization nor equal final test quality follows.
