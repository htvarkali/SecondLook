# Live validation costs and first-hit fidelity

**Joint timing and fidelity criterion not met.** 3 of 4 cells passed. An overall positive claim also requires the separate integrity audit. Each cell has 16 paired starts. The primary comparison is multi versus the per-seed mean of dense and twin. All failures are charged. Wall time includes setup, updates and monitoring. Post-run auditing is excluded.

Passing requires at least 5% lower time per verified solve, a strictly positive lower interval endpoint, matching stop and success for each start, identical secondary counts at matching stops against both dense controls, and |total dense time / total twin time − 1| ≤ 10%. All four cells must pass.

| Cell | Dense mean ms/solve | Multi ms/solve | Saved % | 98.75% interval | Control Δ % | Fastest fixed | Saved vs fastest % | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 726.63 | 509.26 | 29.91 | [22.53, 37.09] | 4.79 | period | -40.15 | Pass |
| CIFAR-10 residual | 1,752.18 | 1,056.19 | 39.72 | [30.89, 47.70] | 7.09 | period | -28.14 | Pass |
| CIFAR-100 plain | 1,402.85 | 1,050.63 | 25.11 | [0.38, 38.92] | 3.80 | period | -31.75 | Pass |
| CIFAR-100 residual | 22,344.89 | 11,350.20 | 49.20 | [−∞, 54.67] | -4.76 | tail | -14.23 | Fail |

Fastest fixed is the least observed cost per solve among average, tail and period with at least one solve. This hindsight comparison has no selection adjustment. A sparse schedule can delay or lose a first hit. A dash denotes an undefined value, including cost with zero solves. Positive savings favor multi.

## Uncertainty and paired outcomes

For each cell, 20,000 resamples draw 16 seed indices with replacement from ascending seed order. All arms use the same index matrix. Central 98.75% empirical percentile intervals use ordered draws 125 and 19,875 with a four-cell Bonferroni allocation. These bootstrap intervals are descriptive, especially with few solves. All draws with zero solves in either arm count as −∞ savings for quantiles. Invalid reports the total followed by multi only, reference only and both. This convention also applies when the reference alone is undefined.

The cost ratio divides multi by the named reference. Median Δ is the paired difference in attempt wall time in ms, multi minus reference, including failures. Lost and gained count solves unique to reference and multi respectively. Delays, earlier stops and secondary accuracy differences in percentage points use common solves. Mismatch counts different secondary counts on equal stops, including failures. The secondary panel has 2,000 images. All and Solved are the mean secondary accuracies in percent on all starts and on solves.

## CIFAR-10 plain

PCG64 seed 92873. Median paired dense minus twin duration was 21.48 ms. Dense and twin agreed on stops and outcomes. All primary conditions passed.

| Arm | Solves | ms/solve | Total ms | Setup ms | Validation ms | Updates | Checks | Images | All % | Solved % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 16 | 743.64 | 11,898.25 | 110.57 | 7,876.82 | 1190 | 119 | 952000 | 32.19 | 32.19 |
| twin | 16 | 709.63 | 11,354.05 | 88.18 | 7,574.40 | 1190 | 119 | 952000 | 32.19 | 32.19 |
| tail | 16 | 422.37 | 6,757.94 | 123.02 | 2,583.74 | 1190 | 39 | 312000 | 32.19 | 32.19 |
| period | 16 | 363.36 | 5,813.75 | 116.42 | 1,277.62 | 1360 | 20 | 160000 | 32.81 | 32.81 |
| one | 16 | 523.67 | 8,378.79 | 221.47 | 4,554.95 | 1190 | 119 | 484608 | 32.19 | 32.19 |
| multi | 16 | 509.26 | 8,148.22 | 447.82 | 3,926.07 | 1190 | 119 | 360192 | 32.19 | 32.19 |
| reuse | 16 | 487.69 | 7,803.00 | 414.91 | 3,921.04 | 1190 | 119 | 385344 | 32.19 | 32.19 |
| pair | 16 | 511.57 | 8,185.15 | 449.73 | 3,974.78 | 1190 | 119 | 365120 | 32.19 | 32.19 |

| Reference | Ratio | Saved % | 98.75% interval | Median Δ ms | Invalid |
|---|---:|---:|---:|---:|---:|
| average | 0.7009 | 29.91 | [22.53, 37.09] | -202.49 | 0 (0, 0, 0) |
| dense | 0.6848 | 31.52 | [23.76, 40.76] | -200.33 | 0 (0, 0, 0) |
| twin | 0.7176 | 28.24 | [20.43, 35.44] | -176.80 | 0 (0, 0, 0) |
| tail | 1.2057 | -20.57 | [-44.27, 5.64] | 116.43 | 0 (0, 0, 0) |
| period | 1.4015 | -40.15 | [-64.57, -18.99] | 159.53 | 0 (0, 0, 0) |
| one | 0.9725 | 2.75 | [-4.62, 10.04] | 1.48 | 0 (0, 0, 0) |
| reuse | 1.0442 | -4.42 | [-11.67, 2.07] | 29.69 | 0 (0, 0, 0) |
| pair | 0.9955 | 0.45 | [-11.44, 12.21] | 11.08 | 0 (0, 0, 0) |

| Reference | Lost | Gained | Common | Delayed | Earlier | Mismatch | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| twin | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| tail | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| period | 0 | 0 | 16 | 0 | 11 | 0 | -0.616 |
| one | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| reuse | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| pair | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |

## CIFAR-10 residual

PCG64 seed 92874. Median paired dense minus twin duration was 7.98 ms. Dense and twin agreed on stops and outcomes. All primary conditions passed.

| Arm | Solves | ms/solve | Total ms | Setup ms | Validation ms | Updates | Checks | Images | All % | Solved % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 16 | 1,812.19 | 28,995.02 | 224.59 | 18,139.00 | 1510 | 151 | 1208000 | 32.02 | 32.02 |
| twin | 16 | 1,692.17 | 27,074.71 | 216.18 | 17,248.09 | 1510 | 151 | 1208000 | 32.02 | 32.02 |
| tail | 16 | 999.63 | 15,994.05 | 181.47 | 6,813.01 | 1510 | 55 | 440000 | 32.02 | 32.02 |
| period | 16 | 824.23 | 13,187.70 | 191.72 | 3,091.70 | 1540 | 26 | 208000 | 32.35 | 32.35 |
| one | 16 | 1,203.38 | 19,254.02 | 414.10 | 9,297.75 | 1510 | 151 | 552256 | 32.02 | 32.02 |
| multi | 16 | 1,056.19 | 16,898.99 | 585.42 | 7,550.04 | 1510 | 151 | 440064 | 32.02 | 32.02 |
| reuse | 16 | 969.72 | 15,515.45 | 523.11 | 6,738.33 | 1510 | 151 | 420032 | 32.02 | 32.02 |
| pair | 16 | 1,002.30 | 16,036.87 | 572.30 | 6,801.44 | 1510 | 151 | 403392 | 32.02 | 32.02 |

| Reference | Ratio | Saved % | 98.75% interval | Median Δ ms | Invalid |
|---|---:|---:|---:|---:|---:|
| average | 0.6028 | 39.72 | [30.89, 47.70] | -649.90 | 0 (0, 0, 0) |
| dense | 0.5828 | 41.72 | [34.11, 49.81] | -613.48 | 0 (0, 0, 0) |
| twin | 0.6242 | 37.58 | [25.44, 48.11] | -586.42 | 0 (0, 0, 0) |
| tail | 1.0566 | -5.66 | [-21.55, 9.24] | 43.76 | 0 (0, 0, 0) |
| period | 1.2814 | -28.14 | [-62.78, 13.68] | 308.70 | 0 (0, 0, 0) |
| one | 0.8777 | 12.23 | [-10.78, 34.24] | -154.87 | 0 (0, 0, 0) |
| reuse | 1.0892 | -8.92 | [-16.20, -2.74] | 78.82 | 0 (0, 0, 0) |
| pair | 1.0538 | -5.38 | [-14.86, 4.26] | 37.33 | 0 (0, 0, 0) |

| Reference | Lost | Gained | Common | Delayed | Earlier | Mismatch | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| twin | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| tail | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| period | 0 | 0 | 16 | 0 | 2 | 0 | -0.322 |
| one | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| reuse | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| pair | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |

## CIFAR-100 plain

PCG64 seed 92875. Median paired dense minus twin duration was 18.51 ms. Dense and twin agreed on stops and outcomes. All primary conditions passed.

| Arm | Solves | ms/solve | Total ms | Setup ms | Validation ms | Updates | Checks | Images | All % | Solved % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 16 | 1,428.98 | 22,863.73 | 123.98 | 14,947.07 | 2210 | 221 | 1768000 | 8.77 | 8.77 |
| twin | 16 | 1,376.71 | 22,027.41 | 92.71 | 14,459.84 | 2210 | 221 | 1768000 | 8.77 | 8.77 |
| tail | 16 | 939.45 | 15,031.24 | 241.88 | 6,091.79 | 2210 | 93 | 744000 | 8.77 | 8.77 |
| period | 13 | 797.42 | 10,366.41 | 138.54 | 1,666.87 | 2400 | 24 | 192000 | 9.04 | 9.17 |
| one | 16 | 948.23 | 15,171.76 | 166.61 | 7,641.65 | 2210 | 221 | 777408 | 8.77 | 8.77 |
| multi | 16 | 1,050.63 | 16,810.05 | 222.32 | 7,920.32 | 2210 | 221 | 637760 | 8.77 | 8.77 |
| reuse | 16 | 913.77 | 14,620.39 | 194.59 | 6,921.39 | 2210 | 221 | 629504 | 8.77 | 8.77 |
| pair | 16 | 913.17 | 14,610.78 | 182.32 | 7,049.86 | 2210 | 221 | 628544 | 8.77 | 8.77 |

| Reference | Ratio | Saved % | 98.75% interval | Median Δ ms | Invalid |
|---|---:|---:|---:|---:|---:|
| average | 0.7489 | 25.11 | [0.38, 38.92] | -434.70 | 0 (0, 0, 0) |
| dense | 0.7352 | 26.48 | [0.71, 39.97] | -448.86 | 0 (0, 0, 0) |
| twin | 0.7631 | 23.69 | [-0.38, 39.15] | -343.02 | 0 (0, 0, 0) |
| tail | 1.1183 | -11.83 | [-60.53, 20.50] | 91.13 | 0 (0, 0, 0) |
| period | 1.3175 | -31.75 | [-89.24, 23.27] | 375.88 | 0 (0, 0, 0) |
| one | 1.1080 | -10.80 | [-52.59, 11.86] | -40.50 | 0 (0, 0, 0) |
| reuse | 1.1498 | -14.98 | [-60.91, 8.97] | 28.41 | 0 (0, 0, 0) |
| pair | 1.1505 | -15.05 | [-51.02, 6.09] | 64.13 | 0 (0, 0, 0) |

| Reference | Lost | Gained | Common | Delayed | Earlier | Mismatch | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| twin | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| tail | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| period | 0 | 3 | 13 | 0 | 9 | 0 | -0.308 |
| one | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| reuse | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |
| pair | 0 | 0 | 16 | 0 | 0 | 0 | 0.000 |

## CIFAR-100 residual

PCG64 seed 92876. Median paired dense minus twin duration was -103.09 ms. Dense and twin agreed on stops and outcomes. The failed conditions were positive lower.

| Arm | Solves | ms/solve | Total ms | Setup ms | Validation ms | Updates | Checks | Images | All % | Solved % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 2 | 21,800.40 | 43,600.79 | 166.27 | 28,813.08 | 2560 | 256 | 2048000 | 7.04 | 8.55 |
| twin | 2 | 22,889.38 | 45,778.76 | 180.16 | 29,784.16 | 2560 | 256 | 2048000 | 7.04 | 8.55 |
| tail | 2 | 9,936.31 | 19,872.63 | 228.73 | 3,669.61 | 2560 | 32 | 256000 | 7.04 | 8.55 |
| period | 2 | 10,262.77 | 20,525.53 | 201.69 | 4,242.99 | 2560 | 32 | 256000 | 7.04 | 8.55 |
| one | 2 | 12,012.31 | 24,024.61 | 262.12 | 8,897.84 | 2560 | 256 | 555136 | 7.04 | 8.55 |
| multi | 2 | 11,350.20 | 22,700.39 | 302.01 | 6,723.61 | 2560 | 256 | 362304 | 7.04 | 8.55 |
| reuse | 2 | 11,278.37 | 22,556.74 | 309.12 | 6,289.29 | 2560 | 256 | 336896 | 7.04 | 8.55 |
| pair | 2 | 10,352.45 | 20,704.90 | 249.64 | 6,157.07 | 2560 | 256 | 343296 | 7.04 | 8.55 |

| Reference | Ratio | Saved % | 98.75% interval | Median Δ ms | Invalid |
|---|---:|---:|---:|---:|---:|
| average | 0.5080 | 49.20 | [−∞, 54.67] | -1,376.18 | 2282 (0, 0, 2282) |
| dense | 0.5206 | 47.94 | [−∞, 53.49] | -1,326.53 | 2282 (0, 0, 2282) |
| twin | 0.4959 | 50.41 | [−∞, 56.37] | -1,388.54 | 2282 (0, 0, 2282) |
| tail | 1.1423 | -14.23 | [−∞, 1.33] | 257.03 | 2282 (0, 0, 2282) |
| period | 1.1060 | -10.60 | [−∞, 5.08] | 196.57 | 2282 (0, 0, 2282) |
| one | 0.9449 | 5.51 | [−∞, 17.09] | -103.20 | 2282 (0, 0, 2282) |
| reuse | 1.0064 | -0.64 | [−∞, 8.85] | 93.97 | 2282 (0, 0, 2282) |
| pair | 1.0964 | -9.64 | [−∞, 2.72] | 93.17 | 2282 (0, 0, 2282) |

| Reference | Lost | Gained | Common | Delayed | Earlier | Mismatch | Secondary Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |
| twin | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |
| tail | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |
| period | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |
| one | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |
| reuse | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |
| pair | 0 | 0 | 2 | 0 | 0 | 0 | 0.000 |

## Integrity and scope

**Overall gate failed.** Across 512 attempts, the audit checked 16,721,856 positions against other predictions or canonical terminal evaluations. It flagged 0 discrepancies. A screening prefix rejected a qualifying terminal checkpoint in 0 attempts. Those attempts remain charged failures. An early rejection with consistent predictions is a screen miss, distinct from an integrity conflict. See [the full summary](analysis.json). The audit includes equal-stop parameters and secondary counts. It cannot verify every unobserved prediction or reconstruct a physical clock.

The run took 648.185 s including data loading (2.179 s), synthetic warm-up (8.183 s), timed attempts (572.562 s), separate endpoint audits (63.781 s) and recording overhead. The device was MPS on arm64 with PyTorch 2.16.0. This intentionally validation-heavy workload uses 8,000 validation images and 3,200 training images. Results do not imply that optimizer updates were faster or that a new workload will benefit.

[Protocol](../PROTOCOL.md) · [Methods and limitations](../README.md) · [Raw attempts](attempts.jsonl) · [Environment](run.json)
