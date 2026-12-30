# Can fewer validation checks reduce elapsed time per success?

**Primary criterion not met across both tasks.** Repaired must save at least 5% versus Dense with a strictly positive lower interval endpoint on each task. It may disagree on at most 5% of Dense hits and lose at most 0.005 mean secondary accuracy on common successes. An undefined quantity fails. Other comparisons are descriptive.

Each policy has 192 paired starts per task. Total time includes failures. Reduction is 100 × (1 − policy time per solve / reference time per solve). Missed and gained count successes unique to reference and policy respectively. Delayed and earlier count changed detection steps on common successes. Secondary Δ averages policy minus reference accuracy on that common subset only. Original uses learning rate 0.003 and may follow different paths.

## Letter

**Repaired versus Dense fails.** The tuned AdamW learning rate was 0.012.

| Policy | Solves | Checks | Total ms | Validation ms | ms/solve | Secondary accuracy on solves |
|---|---:|---:|---:|---:|---:|---:|
| Original | 122 | 3167 | 23314.235 | 2859.428 | 191.100 | 0.66622 |
| Dense | 192 | 1870 | 13878.940 | 1510.717 | 72.286 | 0.68046 |
| End | 192 | 384 | 20968.632 | 452.990 | 109.212 | 0.75364 |
| Tail | 192 | 720 | 11531.833 | 648.286 | 60.062 | 0.68060 |
| BestMask | 192 | 720 | 12202.308 | 630.802 | 63.554 | 0.68060 |
| Repaired | 192 | 720 | 12812.502 | 632.029 | 66.732 | 0.68060 |
| Adaptive | 192 | 776 | 11934.129 | 640.527 | 62.157 | 0.68148 |
| Robust | 192 | 720 | 12478.393 | 618.299 | 64.992 | 0.68060 |

| Policy vs reference | Reduction % | 97.5% interval | Missed | Delayed | Earlier | Gained | Common | Secondary Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original vs Dense | -164.366 | -226.792 to -113.163 | 70 | 122 | 0 | 0 | 122 | -0.014182 |
| End vs Dense | -51.082 | -79.810 to -28.914 | 0 | 192 | 0 | 0 | 192 | 0.073181 |
| Tail vs Dense | 16.911 | -0.379 to 32.450 | 0 | 1 | 0 | 0 | 192 | 0.000138 |
| BestMask vs Dense | 12.080 | -5.425 to 26.150 | 0 | 1 | 0 | 0 | 192 | 0.000138 |
| Repaired vs Dense | 7.684 | -25.777 to 30.545 | 0 | 1 | 0 | 0 | 192 | 0.000138 |
| Adaptive vs Dense | 14.013 | -3.257 to 28.855 | 0 | 17 | 0 | 0 | 192 | 0.001014 |
| Robust vs Dense | 10.091 | -16.115 to 29.307 | 0 | 1 | 0 | 0 | 192 | 0.000138 |
| Repaired vs Original | 65.080 | 53.467 to 73.389 | 0 | 0 | 122 | 70 | 122 | 0.014182 |
| Repaired vs Tail | -11.106 | -42.902 to 9.735 | 0 | 0 | 0 | 0 | 192 | 0.000000 |
| Repaired vs BestMask | -5.001 | -37.573 to 16.816 | 0 | 0 | 0 | 0 | 192 | 0.000000 |
| Adaptive vs Original | 67.474 | 62.105 to 72.312 | 0 | 0 | 122 | 70 | 122 | 0.015195 |
| Adaptive vs Tail | -3.489 | -15.723 to 7.328 | 0 | 16 | 0 | 0 | 192 | 0.000876 |
| Adaptive vs BestMask | 2.198 | -10.364 to 14.733 | 0 | 16 | 0 | 0 | 192 | 0.000876 |
| Adaptive vs Repaired | 6.856 | -13.774 to 24.862 | 0 | 16 | 0 | 0 | 192 | 0.000876 |
| Robust vs BestMask | -2.263 | -29.461 to 17.077 | 0 | 0 | 0 | 0 | 192 | 0.000000 |
| Robust vs Tail | -8.208 | -36.932 to 10.309 | 0 | 0 | 0 | 0 | 192 | 0.000000 |
| Robust vs Repaired | 2.608 | -34.631 to 29.379 | 0 | 0 | 0 | 0 | 192 | 0.000000 |

Repaired disagreed with Dense on 0.521% of Dense hits. Across all starts it saved 878.689 ms on checks. Other time changed by -187.749 ms. The missed-hit charge was 0.000 ms.

Rate selection took 2.036 s, shared with Dense. Additional development took 6.886 s. At the observed rates this would break even after 1240 solves.

## ISOLET

**Repaired versus Dense fails.** The tuned AdamW learning rate was 0.003.

| Policy | Solves | Checks | Total ms | Validation ms | ms/solve | Secondary accuracy on solves |
|---|---:|---:|---:|---:|---:|---:|
| Original | 123 | 3009 | 33594.209 | 3848.347 | 273.124 | 0.91378 |
| Dense | 123 | 3009 | 33081.243 | 3954.466 | 268.953 | 0.91378 |
| End | 72 | 384 | 32481.677 | 670.841 | 451.134 | 0.91850 |
| Tail | 122 | 1104 | 32189.284 | 1614.906 | 263.847 | 0.91407 |
| BestMask | 122 | 1104 | 27890.666 | 1452.335 | 228.612 | 0.91407 |
| Repaired | 122 | 1104 | 31726.767 | 1592.090 | 260.055 | 0.91407 |
| Adaptive | 121 | 1243 | 30867.471 | 1716.204 | 255.103 | 0.91411 |
| Robust | 122 | 1104 | 30071.676 | 1430.005 | 246.489 | 0.91407 |

| Policy vs reference | Reduction % | 97.5% interval | Missed | Delayed | Earlier | Gained | Common | Secondary Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original vs Dense | -1.551 | -16.977 to 9.251 | 0 | 0 | 0 | 0 | 123 | 0.000000 |
| End vs Dense | -67.737 | -110.025 to -37.965 | 51 | 50 | 0 | 0 | 72 | 0.003911 |
| Tail vs Dense | 1.899 | -13.059 to 14.034 | 1 | 2 | 0 | 0 | 122 | 0.000200 |
| BestMask vs Dense | 14.999 | 7.374 to 22.288 | 1 | 2 | 0 | 0 | 122 | 0.000200 |
| Repaired vs Dense | 3.308 | -9.831 to 14.489 | 1 | 2 | 0 | 0 | 122 | 0.000200 |
| Adaptive vs Dense | 5.150 | -5.759 to 14.973 | 2 | 5 | 0 | 0 | 121 | 0.000244 |
| Robust vs Dense | 8.352 | 0.768 to 15.242 | 1 | 2 | 0 | 0 | 122 | 0.000200 |
| Repaired vs Original | 4.785 | -11.257 to 19.857 | 1 | 2 | 0 | 0 | 122 | 0.000200 |
| Repaired vs Tail | 1.437 | -15.415 to 17.820 | 0 | 0 | 0 | 0 | 122 | 0.000000 |
| Repaired vs BestMask | -13.754 | -27.394 to -3.150 | 0 | 0 | 0 | 0 | 122 | 0.000000 |
| Adaptive vs Original | 6.598 | -8.210 to 20.065 | 2 | 5 | 0 | 0 | 121 | 0.000244 |
| Adaptive vs Tail | 3.314 | -14.042 to 20.153 | 1 | 4 | 1 | 0 | 121 | 0.000042 |
| Adaptive vs BestMask | -11.588 | -24.580 to -1.638 | 1 | 4 | 1 | 0 | 121 | 0.000042 |
| Adaptive vs Repaired | 1.904 | -11.921 to 12.818 | 1 | 4 | 1 | 0 | 121 | 0.000042 |
| Robust vs BestMask | -7.820 | -17.376 to 0.580 | 0 | 0 | 0 | 0 | 122 | 0.000000 |
| Robust vs Tail | 6.579 | -7.986 to 21.006 | 0 | 0 | 0 | 0 | 122 | 0.000000 |
| Robust vs Repaired | 5.217 | -6.384 to 15.502 | 0 | 0 | 0 | 0 | 122 | 0.000000 |

Repaired disagreed with Dense on 2.439% of Dense hits. Across all starts it saved 2362.376 ms on checks. Other time changed by +1007.901 ms. The missed-hit charge was 268.953 ms.

Rate selection took 3.602 s, shared with Dense. Additional development took 31.484 s. At the observed rates this would break even after 3539 solves.

## Interpretation

For Repaired to beat Dense, validation time saved must exceed the sum of added nonvalidation time and the number of missed successes times Dense time per solve. This identity requires positive solve counts. The CSV records the exact saving numerator, equal to this surplus multiplied by Dense solves. Break-even divides additional development by positive time saved per solve and rounds up. It assumes stationary costs and success rates.

Each of 10,000 bootstrap replicates resamples whole seed blocks within a task, sharing the same indices across arms. NumPy default_rng seeds are 812370 and 812371 in task order. The 1.25th and 98.75th percentiles round outward to observed order statistics. Any zero-solve replicate suppresses that interval. Dashes indicate undefined or suppressed results. These intervals condition on fitted schedules, fixed panels and this timing environment. They do not adjust for time drift or refitting. The empirical quality and disagreement checks give no population guarantees.

[Time components](summary.csv) · [All contrasts and undefined counts](contrasts.csv)
