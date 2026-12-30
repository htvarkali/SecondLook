# Timing adaptive validation reads

**Joint versus optimized full late on both plain tasks — fail.** The independent integrity audit passed.

Only joint versus full on the plain network determines the decision. Both datasets require a passing integrity audit, at least 12 full hits, identical success flags, stops and secondary counts on all 24 starts, at least 5% savings and a positive lower endpoint. All other comparisons are exploratory.

Deployment time per hit divides total wall time by verified hits, including failures through update 240 in the numerator. Fitting and the separate audit are excluded. Reads count explicit scoring transfers. Secondary accuracy covers all starts. Savings equal 100 × (1 − first cost per hit / second cost per hit). The median difference and faster-start counts compare paired wall times. Lost and gained hits belong to the second and first arm respectively. Delay, earlier detection and secondary differences in percentage points use common hits. Changed steps and secondary counts use all starts.

Each cell shares 20,000 paired PCG64 resamples of sorted seeds across contrasts. Nominal 97.5% intervals use one-based ranks 250 and 19,750. Undefined draws enter as −∞. A dash denotes an undefined point estimate. These intervals omit shared drift and panel uncertainty and give no simultaneous coverage across all contrasts. Block omissions overlap and are descriptive only. This single-device study cannot establish wider hardware transfer.

Across 6,370,960 overlapping prediction positions, the audit recorded 0 conflicts, 0 missed first hits and 0 terminal misses. Repeated positions count separately.

## plain · noisy100

24 paired starts. Primary comparison failed on at least five pct, positive lower. Bootstrap seed 51100.

| Arm | Hits | Wall ms | ms/hit | Audit ms | Updates | Checks | Images | Reads | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 24 | 14,528.080 | 605.337 | 1,634.240 | 3860 | 74 | 444000 | 74 | 8.233 |
| fixed | 24 | 13,962.696 | 581.779 | 1,656.478 | 3860 | 74 | 393552 | 187 | 8.233 |
| adaptive | 24 | 14,647.775 | 610.324 | 1,789.975 | 3860 | 74 | 385360 | 166 | 8.233 |
| joint | 24 | 16,638.216 | 693.259 | 2,059.390 | 3860 | 74 | 383088 | 159 | 8.233 |

| Contrast | Saved % | 97.5% interval | Undefined draws | Median Δ ms | Faster starts | Ties |
|---|---:|---:|---:|---:|---:|---:|
| fixed vs full | 3.892 | [-4.322, 11.799] | 0 | 6.352 | 10 | 0 |
| adaptive vs full | -0.824 | [-9.931, 7.199] | 0 | -12.304 | 13 | 0 |
| joint vs full | -14.525 | [-42.002, 2.007] | 0 | 17.723 | 8 | 0 |
| joint vs fixed | -19.162 | [-44.584, -2.353] | 0 | 11.832 | 8 | 0 |
| joint vs adaptive | -13.589 | [-38.998, 3.241] | 0 | 16.455 | 10 | 0 |
| adaptive vs fixed | -4.906 | [-15.640, 3.503] | 0 | 10.579 | 11 | 0 |

| Contrast | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed vs full | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs full | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs full | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs fixed | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs adaptive | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs fixed | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |

Joint savings against full after omitting each successive block of four starts, in ascending seed order, are -14.467%, -19.827%, -18.358%, -3.787%, -17.754%, -13.326%.

## plain · tiny200

24 paired starts. Primary comparison passed. Bootstrap seed 51101.

| Arm | Hits | Wall ms | ms/hit | Audit ms | Updates | Checks | Images | Reads | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 24 | 16,642.768 | 693.449 | 1,718.623 | 3530 | 137 | 822000 | 137 | 1.769 |
| fixed | 24 | 15,207.090 | 633.629 | 1,730.323 | 3530 | 137 | 646032 | 351 | 1.769 |
| adaptive | 24 | 15,294.540 | 637.272 | 1,742.389 | 3530 | 137 | 614768 | 317 | 1.769 |
| joint | 24 | 15,400.003 | 641.667 | 1,771.627 | 3530 | 137 | 623536 | 283 | 1.769 |

| Contrast | Saved % | 97.5% interval | Undefined draws | Median Δ ms | Faster starts | Ties |
|---|---:|---:|---:|---:|---:|---:|
| fixed vs full | 8.626 | [-0.442, 15.554] | 0 | -41.442 | 16 | 0 |
| adaptive vs full | 8.101 | [1.508, 13.994] | 0 | -24.726 | 19 | 0 |
| joint vs full | 7.467 | [1.448, 12.566] | 0 | -30.674 | 16 | 0 |
| joint vs fixed | -1.269 | [-9.355, 8.016] | 0 | 10.448 | 8 | 0 |
| joint vs adaptive | -0.690 | [-7.082, 5.691] | 0 | 8.461 | 10 | 0 |
| adaptive vs fixed | -0.575 | [-5.307, 4.023] | 0 | -0.583 | 12 | 0 |

| Contrast | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed vs full | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs full | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs full | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs fixed | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs adaptive | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs fixed | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.000 |

Joint savings against full after omitting each successive block of four starts, in ascending seed order, are 9.132%, 4.716%, 7.453%, 6.801%, 8.628%, 7.897%.

## residual · noisy100

8 paired starts. Exploratory transfer only. Bootstrap seed 51110.

| Arm | Hits | Wall ms | ms/hit | Audit ms | Updates | Checks | Images | Reads | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 6 | 12,015.998 | 2,002.666 | 844.094 | 1700 | 66 | 396000 | 66 | 7.744 |
| fixed | 6 | 10,331.338 | 1,721.890 | 877.979 | 1700 | 66 | 260496 | 105 | 7.744 |
| adaptive | 6 | 10,320.347 | 1,720.058 | 838.390 | 1700 | 66 | 235184 | 109 | 7.744 |
| joint | 6 | 9,996.138 | 1,666.023 | 855.587 | 1700 | 66 | 233136 | 99 | 7.744 |

| Contrast | Saved % | 97.5% interval | Undefined draws | Median Δ ms | Faster starts | Ties |
|---|---:|---:|---:|---:|---:|---:|
| fixed vs full | 14.020 | [6.058, 21.821] | 0 | -157.508 | 7 | 0 |
| adaptive vs full | 14.112 | [7.721, 19.714] | 0 | -183.555 | 8 | 0 |
| joint vs full | 16.810 | [10.123, 22.997] | 0 | -198.915 | 8 | 0 |
| joint vs fixed | 3.245 | [-0.928, 6.901] | 0 | -41.407 | 6 | 0 |
| joint vs adaptive | 3.141 | [0.555, 6.207] | 0 | -22.560 | 7 | 0 |
| adaptive vs fixed | 0.106 | [-6.332, 4.834] | 0 | -26.047 | 5 | 0 |

| Contrast | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed vs full | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs full | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs full | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs fixed | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs adaptive | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs fixed | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |

Joint savings against full after omitting each successive block of four starts, in ascending seed order, are 22.494%, 10.148%.

## residual · tiny200

8 paired starts. Exploratory transfer only. Bootstrap seed 51111.

| Arm | Hits | Wall ms | ms/hit | Audit ms | Updates | Checks | Images | Reads | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 6 | 13,480.061 | 2,246.677 | 859.667 | 1620 | 90 | 540000 | 90 | 1.656 |
| fixed | 6 | 12,581.745 | 2,096.957 | 877.121 | 1620 | 90 | 361616 | 187 | 1.656 |
| adaptive | 6 | 12,454.584 | 2,075.764 | 897.143 | 1620 | 90 | 348512 | 197 | 1.656 |
| joint | 6 | 11,709.641 | 1,951.607 | 871.273 | 1620 | 90 | 349680 | 157 | 1.656 |

| Contrast | Saved % | 97.5% interval | Undefined draws | Median Δ ms | Faster starts | Ties |
|---|---:|---:|---:|---:|---:|---:|
| fixed vs full | 6.664 | [-9.411, 16.657] | 1 | -221.122 | 7 | 0 |
| adaptive vs full | 7.607 | [-1.290, 13.834] | 1 | -144.590 | 6 | 0 |
| joint vs full | 13.134 | [9.802, 15.915] | 1 | -218.962 | 8 | 0 |
| joint vs fixed | 6.931 | [-4.524, 21.624] | 1 | -29.899 | 6 | 0 |
| joint vs adaptive | 5.981 | [-3.147, 16.007] | 1 | -52.824 | 5 | 0 |
| adaptive vs fixed | 1.011 | [-12.130, 10.593] | 1 | 0.505 | 4 | 0 |

| Contrast | Lost | Gained | Common | Delayed | Earlier | Stops changed | Secondary changed | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed vs full | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs full | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs full | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs fixed | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| joint vs adaptive | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |
| adaptive vs fixed | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0.000 |

Joint savings against full after omitting each successive block of four starts, in ascending seed order, are 12.073%, 14.087%.


The session took 253.133 seconds including 6.146 seconds loading data and 8.688 seconds warming up. [Frozen design](../PROTOCOL.md) · [Analysis](analysis.json)
