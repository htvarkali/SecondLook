# Do curvature probes repay their four-update fee?

## Question

At update 10 a training run has either hit its monitored accuracy target or is still going. For a survivor, does spending four gradient evaluations on two directional curvature probes reduce charged update-equivalent work per first hit, compared with spending them on gradient variability, spending nothing extra, predicting failure by the deadline, or tuning a fixed timeout? Each of eight combinations of dataset, network and optimizer is judged separately ([protocol](../PROTOCOL.md), [wave-0 report](../results/wave-0/REPORT.md)).

This asks about incremental value. A forecast can be informative and still save too little to repay its price.

## Relation to prior work

Learned restarts are established, and no priority is claimed. [NOVELTY.md](../NOVELTY.md) reviews the sources.

- [Kautz et al.](https://www.cs.cornell.edu/gomes/pdf/2002_kautz_aaai_iaai_dynamic.pdf#page=4) optimize class-dependent cutoffs. Here the class information comes from a training prefix and richer observation has a price.
- [Streeter](https://arxiv.org/pdf/1902.08285#page=3) is the closest machine-learning precedent in that review: learned stopping trees scored by expected work per success, evaluated on image tasks. Our fitted single-decision policies carry no optimality guarantee.
- [Run2Survive](https://proceedings.mlr.press/v129/tornede20a/tornede20a.pdf#page=6) and [Optimus](https://sands.kaust.edu.sa/classes/CS345/S19/papers/optimus.pdf#page=4) predict runtime or remaining steps and act on the prediction.
- [Gagliolo and Schmidhuber](https://ijcai.org/proceedings/2007/0127.pdf#page=4) already protect a learned cutoff that may never succeed by interleaving it with universal restarts.

The scalar objective in the [exploratory opportunity bound](../results/wave-0/OPPORTUNITY.md) has a direct algebraic antecedent, identified in a [source audit](https://github.com/htvarkali/curvature-research/issues/25): [Gergatsouli and Tzamos, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/29d319f7c1513c9ecd81d3a6e9632a6e-Paper-Conference.pdf#page=5), Eq. (3) on page 5 with Eq. (1) on page 3. A uniform-scenario reservation value minimizes (n c + sum of retained values) / (number retained). Let n be the number of attempts and n c the total base cost including every survivor fee. Give early hits value zero, late hits their remaining delay and misses a prohibitively large value. Whenever a hit exists, the minimum keeps every early hit and the fastest k late hits, which is the bound's formula. The positive-part equation gives the same residual, and the fee cap follows. The analogy covers this scalar objective only, not the learning problem or the policies.

A [Jain and Vedam preprint, sections 4.1–4.3](https://arxiv.org/pdf/2610.36544#page=9), also treats a perfect-alarm ceiling and the price of richer restart information, for agent success under a residual budget. Our objective is first-hit work under repeated restarts, which is different. The intended contribution is an empirical diagnosis of one setting and its limits.

## What wave 0 shows

The main hypothesis did not pass: **0 of 8 settings qualified**. A setting needed all four adjusted upper bounds below zero and an estimated 15% saving against TimeCheap. Of 32 paired comparisons on 256 starts per setting, 1 interval favored TimeRich, 12 favored the comparator and 19 included zero ([contrasts](../results/wave-0/contrasts.csv)).

TimeRich used more work per hit than TimeCheap in seven of eight settings. The exception, Fashion CNN AdamW, changed work by -4.26% with interval [-12.44, 2.24]. The one interval favoring TimeRich was against TimeControl on Digits CNN SGD: -5.65% [-11.64, -0.08]. Intervals that include zero do not show equivalence.

## How much room was there?

The following bound is **exploratory**. It was added during evaluation, outside the frozen protocol, and changes no decision. It grants a single decision at update 10 perfect knowledge of the future on the recorded ordinary starts ([details](../results/wave-0/OPPORTUNITY.md)).

With a free signal, four of eight settings still cannot reach 15% below the fitted TimeCheap cost. With the four-update fee, five cannot. So six qualifying settings were unattainable on these records by any one such decision. In Fashion CNN AdamW the cost target is 65.595 updates per hit, against a perfect-information cost of 64.005 free and 68.803 paid; the largest compatible fee is 1.268 updates. These finite-sample figures give no population limit or significance statement, and no evidence that observable features could reach the bound.

## Device time is a separate measurement

Charged updates are not seconds. The computer slept and woke during the [original timing run](../results/wave-0/gpu.csv), with individual measurements up to 1.24 seconds; the spikes cannot be attributed to sleep individually. A [repeated run](../results/wave-0/gpu_replay.csv) on the same Mac, seeds and code, with idle sleep inhibited, is reported separately. Against TimeCheap, the direction of the TimeRich change in seconds per hit reversed in 3 of 8 settings ([comparison](../results/wave-0/README.md)). Three order blocks on one device support no general speed claim.

## Missing controls and next evidence

- **Train five more steps.** Delaying the cheap decision to update 15, charging the intervening work, was not tested. Without it, the value of a probe cannot be separated from that of simply observing more training. Five updates and the four-update fee are close but not identical prices.
- **Independent confirmation.** The opportunity bound was specified after the protocol froze. Any question it motivates needs its own frozen design and fresh starts, with feasibility calibrated on development data only.

## Prospective directions

These are questions for later study, not results, and they leave the wave-0 findings unchanged. Can development data show in advance, with stated statistical confidence, whether any rule in a specified class could meet a savings target? When should the measurement be taken? Is buying a signal better than waiting while training continues productively? Should only some survivors be probed? Would an answer hold on larger tasks and independent external data?

Only wave 0 is reported here. Results cover one checkpoint, an 80-update horizon, two image datasets and small networks, with targets measured on a reused internal monitoring panel.
