# Does optimizing both the thresholds and the next read save real time?

This prospective comparison is separate from the earlier [GPU trial](../syncstudy/FINDINGS.md) and the [fixed-path comparison](../syncstudy/ADAPTIVE.md). The new rule comes from the [constrained decision problem](CAP.md). Hardware variability and the cost of synchronization can erase improvements even for a certified near-optimum of a cost model. A legitimate outcome is that only the cost model improves.

## Predictions and primary comparison

The prediction is positive savings on Tiny ImageNet and smaller, possibly negative, savings on noisy CIFAR-100. Tiny has more opportunities to reject before a hit. The rival prediction is that the extra reads and panel reorder eliminate gains on both. The **joint policy versus full late on the plain CNN** is the sole primary comparison. A joint claim requires the following on both tasks.

1. At least 12 of the 24 full runs succeed on each task. Each start has the same success, stop and secondary count for joint and full. A missed first hit or a changed stop fails this condition.
2. Divide total wall time, including failed attempts through 240 updates, by verified hits. The saving of joint relative to full, 100 × (1 − joint cost / full cost), must be at least 5%. Its nominal 97.5% paired bootstrap interval must have positive lower endpoint.
3. Require a complete roster, verified input digests, successful independent replay and no integrity conflicts anywhere. An undefined comparison cannot pass. Record all signs and failures. No replacement starts or parameter changes.

For each model m and task d draw 20,000 bootstrap samples of the original number of starts with replacement, paired over arms in ascending seed order with PCG64(51100 + 10m + d). Use order statistics 250 and 19,750, one-based. Place undefined savings at negative infinity. Include sensitivity to removing each consecutive four-start block. This does not account for common device drift or dataset variability. Report all six pairwise contrasts, including adaptive versus fixed. Other contrasts and the smaller residual transfer experiment are descriptive.

## What changes

Keep the [existing image split and workload](../syncstudy/PROTOCOL.md), model and optimizer definitions, starting steps 140 and 100, targets 486 and 117, 6,000 validation images, 2,000 secondary images, AdamW, batches, monitoring every 10 updates through 240 and one MPS device. Never train on either panel. The second architecture uses the existing residual variant with no changes to calibration. These are short, low-target runs. The transfer check may have too few hits to estimate a ratio.

| Arm | Rule |
|---|---|
| full | Optimized full late validation on the canonical ordering, one fused scoring read. |
| fixed | The best development-selected subset per component of the older 11-boundary mixture, including the empty set. |
| adaptive | Buy the next read, finish or reject within that same envelope, fitted on development. |
| joint | Optimize rejection and the next prefix together using a likelihood restriction and a separate exact unrestricted upper bound. |

Fit once with [read_rules.py](read_rules.py) on the 12 earlier development trajectories, fees of 250 per **extra** read and 6,000 per missed hit. Select none of the four policies using the evaluation records. Freeze full decision tables before opening new starts. Use lengths 512 through 5,632 by 512. Complete every positive check on all images. The two older policies use the weighted crossing guarantee. The new policy uses an independently checked cap, exact target risk and integer mixing weights. See [CAP.md](CAP.md). The 1% risk limit applies to the first qualifying late-grid checkpoint per start, given uniform order independent of the potential trajectory and order-invariant correctness bits. It is not a simultaneous bound. Check observed overlaps.

For m in (0 plain, 1 residual) use i = 0 through 23 or 0 through 7, respectively. Alternate d in (0 noisy100, 1 tiny200), starting with i mod 2. Set seed = 481000 + 10000m + 1000d + i. Use PCG64(46001 + 1000m + 100d + floor(i/4)), draw a permutation of four arm indices in table order and then a permutation of shifts 0 through 3. Add shift number i mod 4 to (0,1,3,2) modulo four and map through the first permutation. Each arm occupies every position once per block. For the three screens use PCG64(seed + 600000) to permute 6,000 images once. Independently use the first integer in [0, 2³²) from PCG64(seed + 700000) to choose the other component if strictly below its published tick count. Reuse the order and component within a start. The seed offsets represent distinct reproducible pseudorandom streams. The mathematical result assumes ideal randomization.

## Costs and release

Each arm trains from scratch. Time initialization, batch generation, panel permutation for each screen, training, validation, decisions, transfers and completion waits. Use the same fused Metal path, 512-image inference batches, and no extra waits between training updates. Keep data loading, synthetic warm-up, offline fitting, result writing and terminal audits outside the deployment metric. Report shared and audit costs separately. Training time savings per verified hit do not establish faster optimization or pay back offline development costs automatically.

Before timing, compare correctness bits from each possible synthetic prefix and remaining suffix against full validation on both tasks and architectures. Run 256 attempts once in order on the local Mac. Flush every receipt and verify source digests. Stop on exceptions or drift and retain partial records. Compare weights, canonical correctness, secondary counts at equal stops, every overlapping prediction bit and all decisions. Report first misses and any delay or quality difference. Require independent Claude and Codex approval of the complete design and frozen implementation before the first attempt, then independent replay and two evidence reviews before release. Keep the earlier experiments intact.
