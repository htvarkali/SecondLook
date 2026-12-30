# How many validation decisions can the device afford?

## Development measurements

An image-efficient rule can synchronize the GPU too often. After the [paired trial](results/REPORT.md) we ran a separate engineering check with random inputs, a freshly initialized network and every intermediate decision forced to continue. This is a synthetic microbenchmark. No new training, calibration images or outcome data were collected.

The [source](overhead.py) generates 6,000 resident synthetic 32 × 32 inputs for each of the two output widths. Each round times all four variants in balanced order. All variants pay for 6,000 predictions in batches up to 512 and save the correctness bits. There are 32 paired rounds per width, 256 measured passes in total. The reference uses one intermediate decision after 3,584 predictions. The alternative makes 11 or 10 intermediate decisions following the active prefixes of [the fitted schedule](diagnostic.json). A packed variant transfers the finite-output flag and the correctness vector together. All within-width correctness digests matched.

| Output width | Transfer | One check, ms | Many checks, ms | Mean extra ms per decision | Median paired ms | Middle 50% of pairs, ms |
|---|---|---:|---:|---:|---:|---:|
| 100 | Standard | 44.88 | 72.40 | 2.75 | 2.77 | 2.43–3.00 |
| 100 | Packed | 43.13 | 64.05 | 2.09 | 2.07 | 1.78–2.46 |
| 200 | Standard | 46.13 | 70.99 | 2.76 | 2.57 | 2.33–3.21 |
| 200 | Packed | 46.01 | 62.44 | 1.83 | 1.95 | 1.61–2.16 |

The [linear price calculation](FINDINGS.md) put break-even at 0.41 and 0.70 ms per extra decision for the two workloads. Even the packed averages exceed those levels. This comparison includes repeated reductions, kernel launches and transfers. It cannot isolate synchronization time, and full-pass overhead need not equal overhead at early exits. All measurements are from one device. Conditions may differ between the timed study and this check.

To summarize the [raw engineering records](overhead.jsonl) without measurement, run the following from the repository root. To repeat the synthetic benchmark on MPS, use a fresh file path with `--measure` and the environment from [the live study](README.md).

```sh
PYTHONPATH=crossings python -B late/overhead.py late/overhead.jsonl
```

## Scheduled offline probe 4

This proposal uses existing records. It requires an independently approved prediction in the research queue before computation. Its outcome is a sensitivity calculation on known paths. It cannot replace the failed primary claim. No timed attempts can be repeated under this protocol.

For each task, compare six rules in this fixed tie order.

1. Full late control with no intermediate decision.
2. The deployed single check at 3,584.
3. Two checks at 1,536 and 3,584.
4. Two checks at 2,048 and 4,096.
5. Three checks at 1,536, 3,072 and 4,608.
6. The previously fitted many-check rule from diagnostic.json.

Fit the three new rules with [the common-rule optimizer](OPTIMAL.md) on the subthreshold development counts only, using the same per-check risk limit of 1% at every passing count. The start, target, observed paths and all prior rules stay fixed. No optimizer is fit to timing evaluation outcomes.

For each price, choose the rule that maximizes projected net savings on the six development paths, covering late start through first verified hit or horizon. Compute the same quantity for the selected rule and all alternatives over the 16 full late-control paths. Sum over all checks through the first hit or horizon, including failed starts. Average over hypothetical uniform orders and the scheduled mixing coin. Give credit only for images avoided on subthreshold checks. Pay for every active intermediate decision reached on failures and first hits. Show expected first-hit misses separately.

The model multiplies expected avoided images by the task's combined tail and twin validation time per image. Subtract expected active intermediate decisions multiplied by the within-width mean incremental packed price in the table, using full precision. This assigns the same price to the first and all later intermediate decisions. It omits setup differences, fitting, terminal audit, recovery and training-time variation. Check half and zero incremental price as descriptive alternatives. Both price estimates come from observed records, including evaluation timings. This makes the analysis conditional even though the schedules are fit on development paths.

**Primary decision.** At full measured price, the rule selected on development must yield strictly greater projected savings than both zero and the deployed one-look rule in each task. Pay no credit for alternative prices or hindsight winners. A pass motivates a future live comparison. Failure argues against adding look decisions at the measured prices. The half-frequency schedule changes which checkpoints qualify and remains a separate practical competitor.

The [offline implementation](sparse.py) must reproduce its CSV and note byte for byte. Only the reviewed local runner may release this probe after the proposal and output reviews. There is no paid compute or external submission.
