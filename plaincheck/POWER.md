# Does the history contain useful information?

Descriptive one-check calculations on observed histories after the first check. Only steps with full reference bits are eligible. Means integrate over a fresh order at that step. Earlier histories stay fixed. The two columns are rejection probabilities, so higher is better on failures and lower on passes. A guaranteed rejection is certified for every new order. These are neither trajectory forecasts nor timing estimates.

| Task | Full status | Checks | Mean prior IDs | Mean retained correct | Uniform % | History % | Guaranteed |
|---|---|---:|---:|---:|---:|---:|---:|
| noisy100 | fail | 34 | 359.3 | 191.9 | 43.319 | 50.872 | 0 |
| noisy100 | pass | 27 | 381.1 | 226.2 | 0.170 | 0.143 | 0 |
| noisy100 | unavailable | 0 | — | — | — | — | — |
| tiny200 | fail | 142 | 77.9 | 36.9 | 46.827 | 53.372 | 1 |
| tiny200 | pass | 34 | 98.8 | 52.2 | 0.274 | 0.159 | 0 |
| tiny200 | unavailable | 0 | — | — | — | — | — |
