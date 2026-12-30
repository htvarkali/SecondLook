# Packed updates and conditional validation on the plain CNN

Both tasks passed for packed full versus stock full = False. History also passed against packed full and stock full = False.

Integrity passed = True. Overlapping positions checked = 10957920. First-hit misses = 0.

[Design](../PROTOCOL.md) · [Exact summary and matching outcomes](analysis.json) · [Receipts](attempts.jsonl)

All failures count toward wall time. Positive percentages favor the first policy. Undefined resamples count as negative infinity. The intervals are pointwise 97.5% paired bootstrap ranges. Only the prespecified conjunctions support the two claims. This one-device comparison cannot establish performance at mature targets or on new data.

## noisy100

Packed passed = False. Added history passed = False.

| Arm | Hits / 36 | Wall ms | ms per hit | Audit ms | Images | Reads | Updates | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 36 | 13955.823 | 387.662 | 1868.287 | 582000 | 97 | 5650 | 7.971 |
| packed | 36 | 13330.876 | 370.302 | 1797.439 | 582000 | 97 | 5650 | 7.971 |
| fixed | 36 | 13508.083 | 375.225 | 1773.671 | 507168 | 239 | 5650 | 7.971 |
| flat | 36 | 13544.998 | 376.250 | 1787.085 | 582000 | 97 | 5650 | 7.971 |
| fresh | 36 | 13428.948 | 373.026 | 1777.953 | 509520 | 164 | 5650 | 7.971 |
| history | 36 | 13316.143 | 369.893 | 1786.895 | 502272 | 161 | 5650 | 7.971 |

| Contrast | Saved % | Lower | Upper | Undefined draws | Faster | Lost | Gained | Changed stops | Changed secondary |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed vs full | 4.478 | 2.604 | 6.363 | 0 | 32 | 0 | 0 | 0 | 0 |
| fixed vs full | 3.208 | -2.803 | 7.743 | 0 | 30 | 0 | 0 | 0 | 0 |
| fixed vs packed | -1.329 | -6.520 | 2.605 | 0 | 13 | 0 | 0 | 0 | 0 |
| flat vs full | 2.944 | 0.507 | 5.707 | 0 | 28 | 0 | 0 | 0 | 0 |
| flat vs packed | -1.606 | -3.664 | 0.542 | 0 | 6 | 0 | 0 | 0 | 0 |
| fresh vs full | 3.775 | 1.338 | 6.374 | 0 | 29 | 0 | 0 | 0 | 0 |
| fresh vs packed | -0.736 | -3.191 | 1.754 | 0 | 12 | 0 | 0 | 0 | 0 |
| history vs full | 4.584 | 1.962 | 7.429 | 0 | 30 | 0 | 0 | 0 | 0 |
| history vs packed | 0.111 | -2.710 | 2.764 | 0 | 16 | 0 | 0 | 0 | 0 |
| history vs fresh | 0.840 | -1.222 | 2.933 | 0 | 14 | 0 | 0 | 0 | 0 |
| history vs fixed | 1.421 | -2.713 | 7.030 | 0 | 14 | 0 | 0 | 0 | 0 |
| packed vs flat | 1.581 | -0.547 | 3.534 | 0 | 30 | 0 | 0 | 0 | 0 |

## tiny200

Packed passed = True. Added history passed = False.

| Arm | Hits / 36 | Wall ms | ms per hit | Audit ms | Images | Reads | Updates | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 36 | 17591.730 | 488.659 | 1813.993 | 1272000 | 212 | 5360 | 1.881 |
| packed | 36 | 16531.263 | 459.202 | 1830.826 | 1272000 | 212 | 5360 | 1.881 |
| fixed | 36 | 16114.413 | 447.623 | 1822.546 | 1046752 | 588 | 5360 | 1.881 |
| flat | 36 | 17384.100 | 482.892 | 1844.727 | 1272000 | 212 | 5360 | 1.881 |
| fresh | 36 | 16438.497 | 456.625 | 1829.683 | 1052144 | 333 | 5360 | 1.881 |
| history | 36 | 16567.923 | 460.220 | 1834.393 | 1040064 | 328 | 5360 | 1.881 |

| Contrast | Saved % | Lower | Upper | Undefined draws | Faster | Lost | Gained | Changed stops | Changed secondary |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed vs full | 6.028 | 4.300 | 7.733 | 0 | 31 | 0 | 0 | 0 | 0 |
| fixed vs full | 8.398 | 5.213 | 11.436 | 0 | 29 | 0 | 0 | 0 | 0 |
| fixed vs packed | 2.522 | -0.551 | 5.511 | 0 | 20 | 0 | 0 | 0 | 0 |
| flat vs full | 1.180 | -0.433 | 3.038 | 0 | 27 | 0 | 0 | 0 | 0 |
| flat vs packed | -5.159 | -6.694 | -3.678 | 0 | 3 | 0 | 0 | 0 | 0 |
| fresh vs full | 6.556 | 4.054 | 9.014 | 0 | 30 | 0 | 0 | 0 | 0 |
| fresh vs packed | 0.561 | -1.478 | 2.333 | 0 | 20 | 0 | 0 | 0 | 0 |
| history vs full | 5.820 | 1.952 | 8.873 | 0 | 29 | 0 | 0 | 0 | 0 |
| history vs packed | -0.222 | -3.921 | 2.496 | 0 | 20 | 0 | 0 | 0 | 0 |
| history vs fresh | -0.787 | -3.232 | 1.328 | 0 | 18 | 0 | 0 | 0 | 0 |
| history vs fixed | -2.814 | -6.412 | 0.299 | 0 | 13 | 0 | 0 | 0 | 0 |
| packed vs flat | 4.906 | 3.547 | 6.273 | 0 | 33 | 0 | 0 | 0 | 0 |
