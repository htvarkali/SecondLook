# Is the extra GPU decision worth its cost?

## Question and scope

The [first late-grid trial](../late/FINDINGS.md) passed on one of two tasks. [Full-pass profiling](../late/SPARSE.md) found that querying every batch was expensive. We now fuse the scoring operations, remove redundant synchronization points, and ask for a second decision only when the first count puts it in a useful range. The prediction is that the complete method saves at least 5% on both tasks versus the original late implementation. It may fail against an equally optimized full check, particularly on noisy CIFAR-100. The **primary scientific comparison** is against that stronger control. No outcome changes the previous decision.

Only the twelve earlier [development paths](../late/calibration/paths.jsonl) inform the candidate counts. Prior timing results motivate the engineering hypothesis and a round price of 250 images per intermediate decision. No parameters will be chosen on the new starts. The comparison reuses data, targets and hardware. It studies new initializations and orders, not transfer to unseen datasets.

## Fixed workload

Reuse the [published split, preprocessing, CNN, AdamW, batches, seeds-to-data generator and stopping horizon](../late/PROTOCOL.md). Check the same 6,000-image panel and a 2,000-image secondary panel after each attempt, outside deployment time. No official test or validation images. For d = 0 (noisy100) and 1 (tiny200) respectively, retain targets 486 and 117, starts 140 and 100, and an update cap of 240. Inspect every 10 updates from the start, except stride. A positive always requires the full panel.

Six arms per seed, each independently training the same network from scratch on Apple MPS with CPU fallback off.

| Arm | Decision |
|---|---|
| legacy | Original full late implementation in late/live.py, including the explicit waits and two result reads |
| fast, twin | Identical optimized full late controls. One host read of correctness and invalid-value flags at each check |
| one | Same optimization, original 3,584 prefix. Reject counts at or below 265 or 57, otherwise complete the panel |
| pair | Same optimization, two possible intermediate decisions, defined below |
| stride | Optimized full check every 20 updates from the same start, adding 240 if needed |

For pair and one, generate a permutation with NumPy PCG64(seed + 600000), reorder the validation tensors once inside each timed attempt and reuse that order across its checkpoints. The other arms pay no reorder cost. All arms use contiguous inference batches of at most 512. Optimized arms use a fused Metal classifier and retain ordinary FP32 model operations. No optimizer changes, speculative steps, repeated prediction of a prefix, data-dependent changes to training or checkpoint reuse. On the optimized path, queue updates in order without a barrier every ten batches. Obtain the needed validation bits with a single blocking read for each reached decision, then synchronize at the end. Time shared warm-up, data loading and terminal audit separately. Include initialization, shuffling, training, validation, on-path decisions and waits in the attempt clock. Do not infer GPU stage durations from asynchronous host timings.

### Conditional screen

| Task | Reject at 2,560 if ≤ | Inspect at 4,096 only for | Reject there if cumulative ≤ |
|---|---:|---:|---:|
| noisy100 | 181 | 182–201 | 305 |
| tiny200 | 37 | 38–44 | 64 |

Above the indicated window go directly to a complete check. This removes one host round trip when the first count already makes a further rejection unlikely. The brackets were chosen in a development search over batch-aligned deterministic pairs, then over upper window endpoints at the stated price. Verify the chosen rules by exact integer enumeration. Deleting the second rejection on any path only reduces risk compared with the ungated two-look rule. The ungated rejection event decreases as wrong answers turn correct. Its probability at the target bounds the probability at every passing count. Under fixed order-invariant predictions and uniform random order independent of the potential training path this protects the first qualifying late-grid hit at risk at most 1% per start. There is no simultaneous guarantee, no protection before the late start and no proof that hardware is order-invariant. Test overlaps explicitly.

## Paired design and release

For i = 0 through 35, alternate task order starting with d = i mod 2. Seed = 391000 + 1000d + i. For each task and block of six starts, use PCG64(97001 + 100d + floor(i/6)), permute six arm indices in the table order (fast before twin), then permute shifts 0 through 5. Add the shift at i mod 6 modulo six to (0,1,5,2,4,3), then map through the arm permutation. Each arm occupies every position once per block. Use one device sequentially.

The roster comprises 432 attempts. Write and flush each result before proceeding. No repeat of a completed start. Stop for drift, invalid values or interruption and retain partial records. Use frozen source digests. Require independent Claude and Codex reviews of the design and then the exact executable before measurement. No training on new data for development. Require another pair of reviews before releasing results.

Audit every arm, order, cost, observed bit overlap and stopping decision. Check canonical terminal correctness bits outside the timer and compare terminal weights, secondary count and canonical bits at equal stops. Separate legitimate misses from prediction conflicts. No favorable result can pass with a conflict, missing attempt, control disagreement or failed replay.

## Decision

For each task, sum wall times for all starts including failures and divide by verified successes. The primary reference uses the within-seed arithmetic mean of fast and twin time and detections. Compute 100 × (1 − pair cost / reference cost). Separately give the same decision versus legacy. A task passes if savings are at least 5%, the lower endpoint is positive, the reference has at least 18 successes, all fast, twin, legacy and pair success flags, stops and secondary counts match, and total fast time divided by total twin time differs from 1 by at most 0.10. Require both tasks and full integrity. Report smaller effects and point estimates separately. A result against legacy alone cannot establish an algorithmic gain.

Use 20,000 paired draws of 36 seed indices in ascending seed roster order with PCG64(99071 + d). Undefined resamples count as negative infinity. Use order statistics 250 and 19,750, one-based, as nominal 97.5% descriptive intervals for the two primary tasks. Other contrasts are exploratory. These intervals do not capture common device drift, calibration or panel uncertainty. Report time, updates, calibration sensitivity adding the prior six-path cost once per arm, first-hit losses and delays, secondary counts, timing twin discrepancy, comparison with one and stride, and optimized full versus legacy. The sensitivity excludes incremental search and development costs. Never claim those are free or turn the projections into speed claims.
