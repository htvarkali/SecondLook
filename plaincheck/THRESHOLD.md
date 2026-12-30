# How often would the screen have to reject?

Post hoc synthetic benchmark on the same MPS device. Times include the forced scoring path and host reads. Shuffle means a fresh random permutation and full gather, without history-dependent ordering. Cached means scores in the original contiguous order with zero reordering cost. No optimizer or learning is involved. These measurements do not reproduce the conditions of the live experiment.

| Task | Order | Full ms | Reject ms | Continue ms | Break-even | Needed for 5% | Live history reject rate |
|---|---|---:|---:|---:|---:|---:|---:|
| noisy100 | Cached | 29.272 | 18.902 | 32.660 | 24.6% | 74.6% | 34.0% |
| noisy100 | Shuffle | 29.272 | 21.967 | 35.842 | 47.4% | 96.9% | 34.0% |
| noisy100 | Shuffled full alone | 32.186 | — | — | — | — | — |
| tiny200 | Cached | 29.124 | 18.349 | 31.941 | 20.7% | 49.4% | 45.3% |
| tiny200 | Shuffle | 29.124 | 21.463 | 35.096 | 43.8% | 72.4% | 45.3% |
| tiny200 | Shuffled full alone | 32.341 | — | — | — | — | — |

The reference F always uses the original contiguous full panel. A forced early exit R scores 3,584 images. A continuation C scores 3,584 then 2,416. Under a constant additive price, the expected check cost is C − p(C − R). Break-even against full is (C − F)/(C − R). For 5% savings add 5% of the measured packed wall time divided by the number of checks to the numerator. Values above 100% are infeasible under this model. A negative break-even requires no rejections.

## A conditional upper bound

Let W be the packed full wall time with K checks and H hits. Preserve the first hit of every start. At least H checks must complete. Even with perfect decisions, a screen used at every check costs at least (K − H)R + HC under these constant prices. Its saving is bounded by [KF − (K − H)R − HC]/W. If an oracle can send hits straight to full evaluation, replace C by F. The more generous ceiling becomes (K − H)(F − R)/W. This also bounds a rule that chooses freely between the same one-prefix screen and full evaluation whenever R < F < C.

| Task | Order | Most early exits | Always screen ceiling | Oracle bypass ceiling | Max exit ms for 5% with oracle |
|---|---|---:|---:|---:|---:|
| noisy100 | Cached | 61/97 | 3.830% | 4.745% | 18.345 |
| noisy100 | Shuffle | 61/97 | 1.568% | 3.343% | 18.345 |
| tiny200 | Cached | 176/212 | 10.859% | 11.472% | 24.428 |
| tiny200 | Shuffle | 176/212 | 6.856% | 8.157% | 24.428 |

The last column is F − 0.05W/(K − H). These are plug-in bounds conditional on the synthetic mean prices and the observed schedule. They do not bound a different prefix size, other kernels, overlapping work, different devices or different training paths. Sampling error in the estimated prices can change the conclusion.

We rotate all six modes six times in each of four shuffled blocks per width, after warm-up. All bits must agree with the canonical predictions at the corresponding IDs. A cached contiguous panel is an optimistic price comparison only. History requires fresh random sampling, and a fixed reused order would change that guarantee. The loop excludes training overlap, priority selection and policy logic. Treat these as diagnostic thresholds, never as adjusted trial results.
