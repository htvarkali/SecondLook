# Timing validation with fewer GPU waits

**Both tasks against the optimized average — fail.** **Both tasks against legacy — fail.** These are timing and fidelity decisions. Each claim also requires the separate integrity audit.

Pair is the proposed screen. The primary reference averages fast and twin wall times and hits within each seed. Legacy is a separate benchmark. Each gate requires at least 18 reference hits, at least 5% observed savings, a positive lower endpoint, and a fast/twin time ratio within 10% of one. Pair, fast, twin and legacy must match on hit, stopping step and secondary count on all starts. One and stride are exploratory alternatives.

Time per hit charges every attempt, including failures through step 240. The audit clock is separate. Calibration sensitivity excludes incremental search and development costs. All % and Hit % give secondary accuracy on all starts and on successful starts. A dash denotes an undefined estimate. Savings are 100 × (1 − first cost per hit / second cost per hit). Median Δ is first minus second wall time per start. Wins count strictly faster starts. A positive signal requires positive savings and a positive lower endpoint only and is exploratory.

Each task uses 20,000 paired PCG64 resamples of 36 sorted seeds, common to all contrasts, with seeds 99071 and 99072 in display order. Undefined draws count as −∞. Nominal descriptive 97.5% intervals use one-based ranks 250 and 19,750. They do not give simultaneous coverage across all comparisons. Fixed data, device variation and shared conditions limit interpretation.

Lost hits belong only to the second arm and gained hits only to the first. Delays, earlier detections and secondary differences in percentage points use common hits. Changed stops and changed secondary counts use all starts.

## noisy100

Fast wall time divided by twin wall time differed from one by -0.639%. Calibration sensitivity charges 12,212.480 ms once to each 36-start total.

- **Optimized average** failed on at least five pct, positive lower.
- **Legacy** failed on positive lower.

### Cost and secondary accuracy

| Arm | Hits | Wall ms | Audit ms | ms/hit | With calibration | All % | Hit % |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy | 36 | 25,420.399 | 2,711.436 | 706.122 | 1,045.358 | 8.117 | 8.117 |
| fast | 36 | 23,012.180 | 2,752.869 | 639.227 | 978.463 | 8.117 | 8.117 |
| twin | 36 | 23,160.164 | 2,816.557 | 643.338 | 982.573 | 8.117 | 8.117 |
| one | 36 | 23,774.426 | 2,968.932 | 660.401 | 999.636 | 8.117 | 8.117 |
| pair | 36 | 23,467.071 | 2,598.758 | 651.863 | 991.099 | 8.117 | 8.117 |
| stride | 36 | 23,742.469 | 2,718.679 | 659.513 | 998.749 | 8.365 | 8.365 |

| Arm | Updates | Checks | Validation images | Secondary correct |
|---|---:|---:|---:|---:|
| legacy | 5780 | 110 | 660000 | 5844 |
| fast | 5780 | 110 | 660000 | 5844 |
| twin | 5780 | 110 | 660000 | 5844 |
| one | 5780 | 110 | 568192 | 5844 |
| pair | 5780 | 110 | 561904 | 5844 |
| stride | 6000 | 84 | 504000 | 6023 |

### Paired timing

| Contrast | First ms/hit | Second ms/hit | Saved % | 97.5% interval | Invalid | Median Δ ms | Wins | Ties | Saved % with calibration | Positive signal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pair vs average | 651.863 | 641.283 | -1.650 | [-11.184, 6.731] | 0 | 1.047 | 18 | 0 | -1.079 | no |
| pair vs legacy | 651.863 | 706.122 | 7.684 | [-0.755, 15.154] | 0 | -68.835 | 27 | 0 | 5.190 | no |
| pair vs fast | 651.863 | 639.227 | -1.977 | [-12.940, 7.898] | 0 | 4.130 | 17 | 0 | -1.291 | no |
| pair vs twin | 651.863 | 643.338 | -1.325 | [-11.382, 7.639] | 0 | 5.902 | 16 | 0 | -0.868 | no |
| pair vs one | 651.863 | 660.401 | 1.293 | [-12.598, 12.870] | 0 | -1.491 | 18 | 0 | 0.854 | no |
| pair vs stride | 651.863 | 659.513 | 1.160 | [-11.127, 12.789] | 0 | 11.723 | 15 | 0 | 0.766 | no |
| average vs legacy | 641.283 | 706.122 | 9.182 | [4.045, 14.953] | 0 | -54.894 | 30 | 0 | 6.203 | yes |
| one vs average | 660.401 | 641.283 | -2.981 | [-15.035, 6.134] | 0 | 1.568 | 18 | 0 | -1.950 | no |
| stride vs average | 659.513 | 641.283 | -2.843 | [-15.067, 6.319] | 0 | -22.556 | 23 | 0 | -1.859 | no |

### Paired outcomes

| Contrast | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy vs fast | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| twin vs fast | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| one vs fast | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs fast | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| stride vs fast | 0 | 0 | 36 | 14 | 0 | 14 | 14 | 0.249 |
| pair vs legacy | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs twin | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs one | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs stride | 0 | 0 | 36 | 0 | 14 | 14 | 14 | -0.249 |

## tiny200

Fast wall time divided by twin wall time differed from one by -1.399%. Calibration sensitivity charges 13,135.632 ms once to each 36-start total.

- **Optimized average** failed on positive lower.
- **Legacy** passed.

### Cost and secondary accuracy

| Arm | Hits | Wall ms | Audit ms | ms/hit | With calibration | All % | Hit % |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy | 35 | 31,175.913 | 2,677.321 | 890.740 | 1,266.044 | 1.861 | 1.867 |
| fast | 35 | 28,400.882 | 2,737.002 | 811.454 | 1,186.758 | 1.861 | 1.867 |
| twin | 35 | 28,803.897 | 2,723.710 | 822.968 | 1,198.272 | 1.861 | 1.867 |
| one | 35 | 26,467.173 | 2,704.411 | 756.205 | 1,131.509 | 1.861 | 1.867 |
| pair | 35 | 26,144.375 | 2,507.533 | 746.982 | 1,122.286 | 1.861 | 1.867 |
| stride | 34 | 26,776.937 | 2,729.196 | 787.557 | 1,173.899 | 1.892 | 1.904 |

| Arm | Updates | Checks | Validation images | Secondary correct |
|---|---:|---:|---:|---:|
| legacy | 5440 | 220 | 1320000 | 1340 |
| fast | 5440 | 220 | 1320000 | 1340 |
| twin | 5440 | 220 | 1320000 | 1340 |
| one | 5440 | 220 | 1071152 | 1340 |
| pair | 5440 | 220 | 1033136 | 1340 |
| stride | 5740 | 143 | 858000 | 1362 |

### Paired timing

| Contrast | First ms/hit | Second ms/hit | Saved % | 97.5% interval | Invalid | Median Δ ms | Wins | Ties | Saved % with calibration | Positive signal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pair vs average | 746.982 | 817.211 | 8.594 | [-2.038, 17.493] | 0 | -37.233 | 26 | 0 | 5.889 | no |
| pair vs legacy | 746.982 | 890.740 | 16.139 | [7.531, 25.507] | 0 | -77.858 | 31 | 0 | 11.355 | yes |
| pair vs fast | 746.982 | 811.454 | 7.945 | [-1.343, 16.043] | 0 | -42.433 | 24 | 0 | 5.433 | no |
| pair vs twin | 746.982 | 822.968 | 9.233 | [-3.726, 20.048] | 0 | -30.477 | 25 | 0 | 6.341 | no |
| pair vs one | 746.982 | 756.205 | 1.220 | [-8.042, 9.445] | 0 | -5.638 | 21 | 0 | 0.815 | no |
| pair vs stride | 746.982 | 787.557 | 5.152 | [-6.809, 16.074] | 0 | 2.720 | 18 | 0 | 4.397 | no |
| average vs legacy | 817.211 | 890.740 | 8.255 | [-2.810, 19.279] | 0 | -35.862 | 27 | 0 | 5.808 | no |
| one vs average | 756.205 | 817.211 | 7.465 | [-1.505, 15.325] | 0 | -47.219 | 27 | 0 | 5.116 | no |
| stride vs average | 787.557 | 817.211 | 3.629 | [-5.547, 11.040] | 0 | -53.986 | 26 | 0 | 1.561 | no |

### Paired outcomes

| Contrast | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy vs fast | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| twin vs fast | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| one vs fast | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs fast | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| stride vs fast | 1 | 0 | 34 | 17 | 0 | 18 | 15 | 0.035 |
| pair vs legacy | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs twin | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs one | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0.000 |
| pair vs stride | 0 | 1 | 34 | 0 | 17 | 18 | 15 | -0.035 |

## Integrity and GPU interaction

Integrity passed = True. Compared 10,896,384 overlapping correctness bits. Conflicts = 0. First hits rejected = 0. Terminal misses = 0. See [full record](analysis.json) for any affected starts. Overlap counts include repeated checks of the same image. Equality of correctness is weaker than equality of all scores.

Joint decision including integrity, optimized controls = False, legacy = False.

Each optimized decision reads one vector. Legacy reads twice per full check. These are explicit scoring readbacks from the code. They exclude the terminal audit and implicit device barriers. The counters cannot measure the duration of GPU stalls.

| Task | Arm | Checks | Scoring reads | Called second look | Bypassed second look | Audit seconds |
|---|---|---:|---:|---:|---:|---:|
| noisy100 | legacy | 110 | 220 | 0 | 0 | 2.711 |
| noisy100 | fast | 110 | 110 | 0 | 0 | 2.753 |
| noisy100 | twin | 110 | 110 | 0 | 0 | 2.817 |
| noisy100 | one | 110 | 182 | 0 | 0 | 2.969 |
| noisy100 | pair | 110 | 226 | 43 | 49 | 2.599 |
| noisy100 | stride | 84 | 84 | 0 | 0 | 2.719 |
| tiny200 | legacy | 220 | 440 | 0 | 0 | 2.677 |
| tiny200 | fast | 220 | 220 | 0 | 0 | 2.737 |
| tiny200 | twin | 220 | 220 | 0 | 0 | 2.724 |
| tiny200 | one | 220 | 337 | 0 | 0 | 2.704 |
| tiny200 | pair | 220 | 400 | 55 | 96 | 2.508 |
| tiny200 | stride | 143 | 143 | 0 | 0 | 2.729 |

Session 362.752 s, loading 7.555 s and synthetic warm-up 10.302 s. No overlap between attempts. The deployment clock excludes these shared expenses, receipt writing and the separate audit.

The 1% risk bound applies separately to the first qualifying late-grid check for each screened start under independent uniform ordering and order-invariant predictions. No protection applies before monitoring begins. These short runs on fixed images do not establish faster optimizer updates, mature accuracy or performance on other devices.
