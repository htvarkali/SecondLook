# Can a few validation decisions pay for themselves?

Probe 4 | sparse | 1

This is a prediction for the [scheduled offline comparison](../late/SPARSE.md) before computation. It uses released paths and prices. No new timings, retuning or changes to earlier decisions are proposed.

## Full-price prediction

I predict that development selects **one** on noisy CIFAR-100 and **thirds** on Tiny ImageNet. On the 16 late-control paths per task, I expect one to beat zero but tie the deployed rule by construction, and thirds to beat both controls. **Joint prediction — fail.**

The [development counts](../late/calibration/policy.json) include 12 subthreshold checks on noisy and 31 on Tiny, with six first hits each. Tiny offers more chances to exit early per hit that must pay for every look. I expect the 2,048 prefix to catch enough weak Tiny checks to justify a second decision on survivors. On noisy I expect the extra decisions on near-target checks to consume the gain.

**Rival — joint pass.** Development selects thirds on both tasks and it beats both controls on each roster. A later second look at 4,096 could catch enough borderline noisy failures missed at 3,584 to cover its cost. A different selection refutes the corresponding forecast even if the joint verdict agrees.

## Frozen comparison

[Primary decision](../late/SPARSE.md) reproduced verbatim

> At full measured price, the rule selected on development must yield strictly greater projected savings than both zero and the deployed one-look rule in each task. Pay no credit for alternative prices or hindsight winners. A pass motivates a future live comparison. Failure argues against adding look decisions at the measured prices. The half-frequency schedule changes which checkpoints qualify and remains a separate practical competitor.

The [implementation](../late/sparse.py) maximizes projected net savings separately on six development paths per task at each price. First in this order wins ties.

| Rule | Intermediate prefixes out of 6,000 |
|---|---|
| tail | None, full late reference |
| one | 3,584 |
| early_pair | 1,536 and 3,584 |
| thirds | 2,048 and 4,096 |
| quarters | 1,536, 3,072 and 4,608 |
| many | Previously fitted active boundaries every 512 through 5,632, starting at 512 on noisy and 1,024 on Tiny |

Only the three new grids use new fits. The [common-rule optimizer](../late/OPTIMAL.md) maximizes expected images avoided on subthreshold development checks. Under uniform order independent of fixed predictions, the mixture of up to two cutoff schedules must reject with probability at most 1% at every passing full count. This is a per-check constraint. Every claimed hit needs full verification.

Keep the [late protocol](../late/PROTOCOL.md) and fitted starts of 140 and 100 updates, targets 486 and 117 respectively. Count every tenth update from the start through first verified hit or update 240, including failures. Score all six rules on the same 16 tail paths per task. Average over uniform orders and the mixing coin. Credit only images avoided below target. Charge every active intermediate decision reached, including the first and those on first hits. Report expected first-hit misses separately.

## Prices and evidence against extra looks

Multiply expected credited images by combined tail and twin validation time per image, then subtract expected decisions times the packed fee. Use unrounded inputs throughout. Half and zero fees are descriptive only.

- The [diagnostic](../late/diagnostic.json) gives 7,953.09 and 8,394.44 ns per image. Many expects 452.95 and 810.53 active decisions against 50 and 110 for one. Expected first misses rise from 0.0192 to 0.0277 and from 0.0310 to 0.0387.
- The [synthetic MPS benchmark](../late/overhead.py) forced full passes in 32 paired rounds per width. Packed many minus packed single divided by 10 or 9 extra decisions averaged [2.09 and 1.83 ms](../late/SPARSE.md), above the [many versus one break-even estimates](../late/FINDINGS.md) of 0.41 and 0.70 ms. This comparison leaves the sparse grids unresolved.

## What the clocks measured

The [earlier live trial](../late/FINDINGS.md) failed jointly. One saved 4.86% on noisy and 6.50% on Tiny against the average late controls. Half-frequency cost less on both but delayed 10/16 and 6/15 hits.

The separate [Metal trial](../syncstudy/README.md) used [conditional thresholds fit on development](../syncstudy/PROTOCOL.md) at a nominal price of 250 images. It inspected 4,096 only for counts of 182–201 or 38–44 at 2,560. Its [measured costs](../syncstudy/results/REPORT.md) include failed starts and use the matched optimized fast and twin average within seed.

| Task | Conditional vs optimized ms per hit | Saving and nominal 97.5% interval |
|---|---:|---:|
| Noisy CIFAR-100 | 651.86 vs 641.28 | −1.65% [−11.18, 6.73] |
| Tiny ImageNet | 746.98 vs 817.21 | 8.59% [−2.04, 17.49] |

Neither passed. The conditional screen matched stops, but [half-frequency monitoring](../syncstudy/FINDINGS.md) delayed 14/36 and 17/34 shared hits and lost one Tiny hit. These measurements supply context only.

The projection reuses evaluation clocks and paths. A constant fee from forced passes may misprice early exits. It bundles reductions, launches and transfers. Setup differences, fitting, terminal audit, recovery after misses and training-time variation are omitted. No projected gain establishes a wall-time improvement or transfer beyond this small CNN and one device.
