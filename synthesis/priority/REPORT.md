# A better price threshold did not yield a reliable training speedup

**Primary outcome: failed on both tasks.** We timed 200 attempts on a shared M1 CPU. All five arms reached the same first scheduled passing checkpoint on each of 20 starts per task. The [frozen audit](analyze.py) reproduced all decisions, found no discrepant predictions on overlapping examples and found no false rejections. These observations do not prove that the risk is zero. There were no failed attempts or undefined bootstrap resamples. Neither task met the joint criterion in the [protocol](PROTOCOL.md).

## Timing evidence

The table gives forecast and observed milliseconds per verified hit. Setup, training and validation are observed mean milliseconds per start through the first hit. Timer gaps account for small differences in totals. The forecast charged for training but omitted the cost of reordering inputs. Every timed screen paid that cost.

| Task | Arm | Forecast | Observed | Setup | Train | Validate | Images scored |
|---|---|---:|---:|---:|---:|---:|---:|
| MNIST | Full | 1212.7 | 941.7 | 5.8 | 852.7 | 83.1 | 589,824 |
| MNIST | Uniform single | 1202.6 | 992.6 | 33.1 | 879.7 | 79.7 | 557,056 |
| MNIST | Uniform multi | 1200.5 | 1017.5 | 27.5 | 911.4 | 78.6 | 529,408 |
| MNIST | Ranked single | 1178.8 | 1027.7 | 27.5 | 926.7 | 73.5 | 467,968 |
| MNIST | Ranked multi | 1174.1 | 1000.2 | 28.5 | 906.8 | 65.0 | 445,440 |
| Fashion | Full | 994.1 | 1714.8 | 7.1 | 1303.5 | 404.1 | 1,818,624 |
| Fashion | Uniform single | 966.6 | 1633.5 | 23.7 | 1306.9 | 302.8 | 1,308,672 |
| Fashion | Uniform multi | 966.5 | 1615.1 | 55.8 | 1273.2 | 286.1 | 1,270,784 |
| Fashion | Ranked single | 955.2 | 1578.2 | 35.5 | 1280.2 | 262.4 | 1,173,504 |
| Fashion | Ranked multi | 954.8 | 1586.2 | 33.3 | 1287.5 | 265.4 | 1,137,664 |

The development model predicted savings against uniform multi of 2.20% and 1.21%, below the 3% criterion. The [analysis output](summary.json) compares ranked multi against all controls. Positive values mean less elapsed time. Each interval uses 20,000 paired resamples of starts. These intervals condition on the fixed data, rules and one timing session. Shared system load may correlate different starts. The computer was in use during measurement. The design balanced order positions, with no attempt to isolate the machine or GPU.

| Task | Comparator | Saving | 97.5% interval | First half | Second half |
|---|---|---:|---:|---:|---:|
| MNIST | Full | −6.22% | [−13.35, −0.38] | −6.64% | −5.80% |
| MNIST | Uniform single | −0.77% | [−8.54, 6.49] | 2.52% | −4.36% |
| MNIST | Uniform multi | 1.69% | [−6.85, 9.16] | 5.09% | −2.03% |
| MNIST | Ranked single | 2.67% | [−6.46, 10.64] | 4.40% | 0.84% |
| Fashion | Full | 7.50% | [−3.29, 13.95] | 11.14% | 3.44% |
| Fashion | Uniform single | 2.89% | [−11.25, 11.83] | 4.14% | 1.58% |
| Fashion | Uniform multi | 1.79% | [−7.57, 8.23] | 2.47% | 1.09% |
| Fashion | Ranked single | −0.50% | [−12.69, 6.05] | 3.35% | −4.78% |

On MNIST the ranked multi arm saved 18.1 ms of validation relative to full scoring, but setup alone cost 22.6 ms more. The same training updates took 54.1 ms longer on average. On Fashion-MNIST it saved 138.6 ms in validation and paid 26.2 ms more for setup. At the actual full-arm check counts, development prices predicted 83.4 and 166.2 ms of validation per start. The observations were 83.1 and 404.1 ms. This price drift, variation in training time and different numbers of eligible checks all matter. We cannot attribute the training-time differences to a particular cause.

**Auxiliary cost.** To deploy on a fresh panel we charged the four ranking models once, including scoring and sorting. These costs were 4.67 and 7.41 seconds, excluding development and search. Across 20 starts this made ranked multi 21.26% and 21.14% slower than uniform multi. Extrapolating the unadjusted means would require 272 and 256 starts to recover the cost. Both uncertainty intervals allow no recovery. If past predictions are already available that calculation changes.

## Post hoc comparison under linear scoring cost

The [finite price certificate](PRICES.md) uses every full-arm checkpoint through first hit, including hits. It grants the uniform comparator arbitrary adaptive visits, randomized tests and knowledge of the empirical distribution. It withholds item identities and all information beyond the observed correctness bits. It requires risk control at every passing count, conditional on the first chosen length. The ranked single rule uses the frozen group and frozen read length. It pays for the entire group, without a charge for learning it. The unit is one full panel of image work.

| Task | Checks | Failures | Share of errors in group on failures | Best single uniform on grid | Upper bound for uniform adaptive, all lengths | Ranked single |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 48 | 28 | 84.72% in 12.5% of items | 0.09358 | 0.14620 | 0.20205 |
| Fashion | 148 | 128 | 88.29% in 25% of items | 0.27230 | 0.32043 | 0.35989 |

The [integer enclosures](frontier.json) imply price advantages of at least 38.2% and 12.3% over every such uniform adaptive policy on these empirical laws. For example, the first ratio is at least $2020523563/1461951060$. The second is at least $3598860674/3204212673$. This is a separation in information value on two particular populations of checkpoints. The direct timing study used a finite search and a different endpoint. The price guarantee has no implication that these percentages are obtainable as training-time savings.

## Post hoc scheduling comparison

The [schedule optimizer](SCHEDULES.md) compared 32,767 and 2,097,151 possible nonempty subsets of the late grid by dynamic programming. It fitted schedules on development only. The [replay](schedules.json) charges measured segments from complete full-arm training paths, assuming no timing interaction when checks are omitted.

| Task | Schedule fit on development | Replayed ms per hit | Delayed | Lost |
|---|---|---:|---:|---:|
| MNIST | Full grid | 941.6 | 0 | 0 |
| MNIST | Best late start | 945.3 | 8 | 0 |
| MNIST | Preserve development first hits | 952.4 | 11 | 0 |
| MNIST | Best subset | 979.1 | 15 | 0 |
| Fashion | Full grid | 1714.7 | 0 | 0 |
| Fashion | Best late start | 1538.2 | 2 | 0 |
| Fashion | Preserve development first hits | 2415.1 | 2 | 5 |
| Fashion | Best subset | 2415.1 | 2 | 5 |

The fitted Fashion late start moved to update 224 and was cheaper in replay than the measured ranked policies, at the cost of two delayed hits. Selecting the best subset directly on evaluation in hindsight gave 941.6 and 1492.9 ms per hit with zero and seven delays respectively. The latter choices are descriptive lower benchmarks for common fixed schedules under additive replay. They have no protection for first hits on new starts.

## Interpretation

A strong ranker and a failed timing test can coexist. The available failures were concentrated in predictable items. How much of that opportunity became elapsed savings depended on the number of failed checks, packing cost, training time and the expense of obtaining a ranker. A useful replication should measure these terms on a second device, include a baseline that reuses packed batches across starts, compare to cached historical scores, and specify whether delayed hits are acceptable before measuring. No evaluation outcome was used to revise or rerun the frozen test.
