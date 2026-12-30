# Fresh residual validation

Primary two-task speed criterion passed = False. Additional advantage over fixed-order controls passed = False.

Integrity passed = True. Overlapping positions checked = 16135488. First-hit misses = 0.

[Design](../PROTOCOL.md) · [Exact summary and matching outcomes](analysis.json) · [Receipts](attempts.jsonl)

All failures count toward wall time. Positive percentages favor the first policy. Undefined resamples count as negative infinity. The intervals are pointwise 97.5% paired bootstrap ranges. Only the prespecified conjunctions support the two claims. This one-device comparison cannot establish performance at mature targets or on new data.

## noisy100

Primary passed = True. Added value passed = False.

| Arm | Hits / 36 | Wall ms | ms per hit | Audit ms | Images | Reads | Updates | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 32 | 40880.056 | 1277.502 | 3086.616 | 1602000 | 267 | 7350 | 8.001 |
| fixed | 32 | 36157.536 | 1129.923 | 3061.247 | 1089408 | 449 | 7350 | 8.001 |
| adaptive | 32 | 34743.043 | 1085.720 | 3104.140 | 997440 | 476 | 7350 | 8.001 |
| joint | 32 | 34696.747 | 1084.273 | 3063.049 | 981712 | 430 | 7350 | 8.001 |
| pair | 32 | 35267.915 | 1102.122 | 3052.354 | 1016720 | 412 | 7350 | 8.001 |
| flexible | 32 | 35819.701 | 1119.366 | 3091.624 | 1007408 | 476 | 7350 | 8.001 |

| Contrast | Saved % | Lower | Upper | Undefined draws | Faster | Changed stops | Changed secondary |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint vs full | 15.125 | 12.611 | 17.676 | 0 | 35 | 0 | 0 |
| joint vs fixed | 4.040 | 2.186 | 6.253 | 0 | 30 | 0 | 0 |
| joint vs adaptive | 0.133 | -1.394 | 1.445 | 0 | 23 | 0 | 0 |
| joint vs pair | 1.620 | -0.153 | 3.468 | 0 | 22 | 0 | 0 |
| joint vs flexible | 3.135 | -0.088 | 8.487 | 0 | 23 | 0 | 0 |
| fixed vs full | 11.552 | 8.638 | 14.001 | 0 | 34 | 0 | 0 |
| adaptive vs full | 15.012 | 12.519 | 17.543 | 0 | 35 | 0 | 0 |
| pair vs full | 13.728 | 10.733 | 16.667 | 0 | 34 | 0 | 0 |
| flexible vs full | 12.379 | 6.987 | 16.241 | 0 | 33 | 0 | 0 |
| adaptive vs fixed | 3.912 | 2.040 | 6.115 | 0 | 31 | 0 | 0 |
| adaptive vs pair | 1.488 | -0.573 | 3.706 | 0 | 18 | 0 | 0 |
| adaptive vs flexible | 3.006 | -0.032 | 8.110 | 0 | 20 | 0 | 0 |

## tiny200

Primary passed = False. Added value passed = False.

| Arm | Hits / 36 | Wall ms | ms per hit | Audit ms | Images | Reads | Updates | Secondary % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 17 | 57491.894 | 3381.876 | 3140.893 | 2916000 | 486 | 8100 | 1.628 |
| fixed | 17 | 46886.525 | 2758.031 | 3120.589 | 1744560 | 897 | 8100 | 1.628 |
| adaptive | 17 | 44982.344 | 2646.020 | 3118.158 | 1603104 | 972 | 8100 | 1.628 |
| joint | 17 | 44967.516 | 2645.148 | 3124.461 | 1660000 | 783 | 8100 | 1.628 |
| pair | 17 | 46079.896 | 2710.582 | 3122.146 | 1723936 | 702 | 8100 | 1.628 |
| flexible | 17 | 45905.866 | 2700.345 | 3126.799 | 1719200 | 840 | 8100 | 1.628 |

| Contrast | Saved % | Lower | Upper | Undefined draws | Faster | Changed stops | Changed secondary |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint vs full | 21.785 | 19.577 | 23.870 | 0 | 36 | 0 | 0 |
| joint vs fixed | 4.093 | 1.199 | 7.474 | 0 | 29 | 0 | 0 |
| joint vs adaptive | 0.033 | -1.563 | 1.604 | 0 | 19 | 0 | 0 |
| joint vs pair | 2.414 | 0.227 | 5.014 | 0 | 25 | 0 | 0 |
| joint vs flexible | 2.044 | -0.830 | 4.808 | 0 | 28 | 0 | 0 |
| fixed vs full | 18.447 | 16.040 | 20.642 | 0 | 36 | 0 | 0 |
| adaptive vs full | 21.759 | 19.366 | 24.056 | 0 | 36 | 0 | 0 |
| pair vs full | 19.850 | 17.052 | 22.279 | 0 | 35 | 0 | 0 |
| flexible vs full | 20.152 | 17.152 | 22.965 | 0 | 36 | 0 | 0 |
| adaptive vs fixed | 4.061 | 1.308 | 7.453 | 0 | 24 | 0 | 0 |
| adaptive vs pair | 2.382 | 0.076 | 5.064 | 0 | 22 | 0 | 0 |
| adaptive vs flexible | 2.012 | -0.708 | 4.479 | 0 | 26 | 0 | 0 |
