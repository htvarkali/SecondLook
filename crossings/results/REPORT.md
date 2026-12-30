# Can validation success disappear as training loss falls?

[Protocol](../PROTOCOL.md) · [Reproduction](../README.md) · [Paths](paths.jsonl) · [Events](events.jsonl) · [All schedule comparisons](schedules.jsonl)

Two networks per dataset, 16 starts per network and 1,088 measured checkpoints. The unit of replication is a training start.

![Paired validation results and an illustrative trajectory](figure.png)

## Validation reversals during a local training loss decrease

**Criterion not met.** 0/4 complete cells had at least 4 confirmed starts out of 16. The descriptive criterion requires at least three cells, covering both tasks and models.

Panel A selects one first-hit reversal per start, preferring the largest drop and then the earliest pair. Panel B must cross the same threshold at that pair. Each drop must be at least 10 of 1,000 correct while full training loss falls by more than 0.000001. Starts without a candidate count as unconfirmed.

| Cell | Observed | A candidates | 95% Wilson | B confirmed | 95% Wilson | CE never rises | CE always falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 16/16 | 13 | 57.0%–93.4% | 1 | 1.1%–28.3% | 1 | 1 |
| CIFAR-10 residual | 16/16 | 14 | 64.0%–96.5% | 3 | 6.6%–43.0% | 0 | 0 |
| CIFAR-100 plain | 16/16 | 5 | 14.2%–55.6% | 0 | 0.0%–19.4% | 6 | 6 |
| CIFAR-100 residual | 16/16 | 5 | 14.2%–55.6% | 0 | 0.0%–19.4% | 5 | 5 |

Intervals use all observed starts in each cell, conditional on the fixed data panels. The last two columns count starts across all 17 checks. Local improvement does not require uninterrupted improvement. No claim concerns steps between checks.

### Follow-up at the selected threshold

First-hit agreement requires B’s first hit at the same check as A. Confirmation alone allows an earlier B hit. Neither returns means both remain below target after the drop. The last column counts drops ending at the horizon, with no later observation.

| Cell | A returns / candidates | Agree / candidates | Agree / confirmed | Neither returns / confirmed | Both end below / confirmed | No follow-up / confirmed |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 10/13 | 4/13 | 1/1 | 0/1 | 0/1 | 0/1 |
| CIFAR-10 residual | 14/14 | 5/14 | 3/3 | 0/3 | 0/3 | 0/3 |
| CIFAR-100 plain | 5/5 | 0/5 | — | — | — | — |
| CIFAR-100 residual | 4/5 | 2/5 | — | — | — | — |

### Fixed thresholds on each panel

Counts are starts. A loss is a transition from meeting the target to missing it. Recovered means the first loss was followed by a hit. Below at end requires an earlier hit. Both can hold after repeated losses. Changes count transitions in either direction.

| Cell | Panel | Target | Hit | Never | Lost | Recovered | Below at end | ≥2 losses | ≥7 changes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | A | 20% | 16 | 0 | 3 | 3 | 0 | 0 | 0 |
| CIFAR-10 plain | B | 20% | 16 | 0 | 3 | 3 | 0 | 0 | 0 |
| CIFAR-10 plain | A | 30% | 16 | 0 | 3 | 3 | 0 | 0 | 0 |
| CIFAR-10 plain | B | 30% | 16 | 0 | 5 | 5 | 0 | 0 | 0 |
| CIFAR-10 plain | A | 40% | 5 | 11 | 3 | 0 | 3 | 0 | 0 |
| CIFAR-10 plain | B | 40% | 1 | 15 | 0 | 0 | 0 | 0 | 0 |
| CIFAR-10 residual | A | 20% | 16 | 0 | 2 | 2 | 0 | 0 | 0 |
| CIFAR-10 residual | B | 20% | 16 | 0 | 2 | 2 | 0 | 0 | 0 |
| CIFAR-10 residual | A | 30% | 16 | 0 | 10 | 10 | 0 | 0 | 0 |
| CIFAR-10 residual | B | 30% | 16 | 0 | 7 | 7 | 0 | 2 | 0 |
| CIFAR-10 residual | A | 40% | 3 | 13 | 1 | 0 | 1 | 0 | 0 |
| CIFAR-10 residual | B | 40% | 0 | 16 | 0 | 0 | 0 | 0 | 0 |
| CIFAR-100 plain | A | 4% | 16 | 0 | 3 | 3 | 0 | 0 | 0 |
| CIFAR-100 plain | B | 4% | 16 | 0 | 1 | 1 | 0 | 0 | 0 |
| CIFAR-100 plain | A | 8% | 12 | 4 | 8 | 6 | 3 | 1 | 0 |
| CIFAR-100 plain | B | 8% | 16 | 0 | 6 | 5 | 1 | 2 | 0 |
| CIFAR-100 plain | A | 12% | 0 | 16 | 0 | 0 | 0 | 0 | 0 |
| CIFAR-100 plain | B | 12% | 0 | 16 | 0 | 0 | 0 | 0 | 0 |
| CIFAR-100 residual | A | 4% | 16 | 0 | 4 | 4 | 0 | 0 | 0 |
| CIFAR-100 residual | B | 4% | 16 | 0 | 1 | 1 | 0 | 0 | 0 |
| CIFAR-100 residual | A | 8% | 4 | 12 | 1 | 0 | 1 | 0 | 0 |
| CIFAR-100 residual | B | 8% | 6 | 10 | 3 | 2 | 1 | 0 | 0 |
| CIFAR-100 residual | A | 12% | 0 | 16 | 0 | 0 | 0 | 0 | 0 |
| CIFAR-100 residual | B | 12% | 0 | 16 | 0 | 0 | 0 | 0 | 0 |

### Secondary scan of 1,000 thresholds

Each start uses the smallest positive correct count maximizing the number of changes on A. B uses exactly that threshold. Counts include all observed starts in each cell.

| Cell | ≥7 changes on A | ≥7 on both |
|---|---:|---:|
| CIFAR-10 plain | 1 | 0 |
| CIFAR-10 residual | 3 | 1 |
| CIFAR-100 plain | 3 | 0 |
| CIFAR-100 residual | 0 | 0 |

## Fixed validation schedules

The main targets are 30% on CIFAR-10 and 8% on CIFAR-100. Each cost is modeled milliseconds per detected start across all 16 starts, including failed work. Interval and check prices are cell medians in ms for ten updates and one A check. Both panels use those prices. Only selected checks and training through the observed stop are charged. B checks and training-loss audits add no separate charge.

| Cell and panel | Interval / check | Dense hits | Dense | Support | Every 4 | Best period | Best | Persist | Lost | Limit, persistent → actual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR10 plain A | 34.9 / 10.6 | 16 | 318.21 | 275.61 | 330.06 | 291.92 | 267.81 | 267.81 | 0 | 1/15 → 1/15 |
| CIFAR10 plain B | 34.9 / 10.6 | 16 | 383.71 | 330.46 | 367.64 | 357.72 | 325.51 | 325.51 | 0 | 1/15 → 1/7 |
| CIFAR10 residual A | 57.8 / 16.3 | 16 | 618.43 | 536.85 | 619.54 | 609.09 | 525.16 | 525.16 | 0 | 1/15 → 1/15 |
| CIFAR10 residual B | 57.8 / 16.3 | 16 | 715.70 | 617.80 | 743.28 | 680.22 | 606.11 | 608.32 | 0 | 1/15 → 1/15 |
| CIFAR100 plain A | 38.1 / 10.9 | 12 | 934.48 | 774.01 | 1,014.37 | 847.22 | 774.01 | 779.86 | 0 | 3/13 → 4/9 |
| CIFAR100 plain B | 38.1 / 10.9 | 16 | 599.67 | 512.14 | 654.46 | 566.46 | 509.74 | 516.51 | 0 | 1/7 → 1/7 |
| CIFAR100 residual A | 60.8 / 16.5 | 4 | 4,993.78 | 4,067.70 | 5,625.75 | 4,067.70 | 4,067.70 | 5,361.16 | 1 | 1/15 → 259/13 |
| CIFAR100 residual B | 60.8 / 16.5 | 6 | 3,213.24 | 2,686.81 | 3,323.54 | 2,673.15 | 2,673.15 | 2,678.66 | 0 | 2/15 → 2/11 |

Best searches all 32,768 schedules. Best period searches strides 1–16. Persist optimizes assuming that hits last, then uses that same mask on actual rows. Lost counts detections it misses relative to dense monitoring. Each corresponds to 6.25 percentage points of starts. An infinite cost means zero detections. A dash means no dense hit and no finite choice. The limit is the largest check price divided by interval price for which support is optimal.

Of 8 main comparisons with a dense hit, persistence missed detections in 1 and had higher cost than the best actual schedule in 5. In 5, even choosing the best actual outcome among all persistence ties left excess cost. This last choice uses hindsight.

### Sensitivity across targets

Each price covers 24 combinations of dataset, model, panel and target. Targets are 20%, 30%, 40% on CIFAR-10 and 4%, 8%, 12% on CIFAR-100. Across 19 combinations with a dense hit, using the complete log raised the support price limit in 12. Counts share paths and are descriptive.

| Check / interval | Eligible | Support optimal | Certified | Nonlocal | Joint deletion | Persistence ties | Persist worse | Worse under every tie break |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| measured | 19 | 10 | 9 | 0 | 0 | 12 | 9 | 9 |
| 0.05 | 19 | 19 | 19 | 0 | 0 | 12 | 0 | 0 |
| 0.25 | 19 | 10 | 9 | 0 | 0 | 12 | 9 | 9 |
| 1 | 19 | 6 | 5 | 0 | 0 | 12 | 7 | 7 |
| 4 | 19 | 4 | 3 | 0 | 0 | 12 | 10 | 9 |

Eligible requires at least one dense hit. Certified uses only misses at the next support point. Nonlocal counts improvements over support missed by every single deletion. Joint deletion counts the subset achievable by deletions alone. Persistence ties count cases with multiple optimal masks under that assumption. Ordinary ties use the smallest mask. These are in-sample comparisons using component prices. They do not measure end-to-end speed.

## Measured wall time

Recorded in seconds on Darwin arm64 using MPS, PyTorch 2.16.0 and Python 3.12.4. The initial load across both tasks took 2.083 s and is separate. A, B and audit columns measure synchronized inference and transfer. Other includes switching modes, aggregating predictions and other within-run overhead. Wall time excludes saving each record. Each run completed all 160 optimizer updates, 17 evaluations per panel and 17 training audits. These runs measured the cost of observing trajectories. No competing schedule ran live.

| Cell | Setup | Updates | A | B | Training audits | Other | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 1.263 | 11.704 | 4.186 | 3.024 | 8.625 | 0.158 | 28.960 |
| CIFAR-10 residual | 0.239 | 17.787 | 4.763 | 4.649 | 13.917 | 0.211 | 41.565 |
| CIFAR-100 plain | 0.230 | 12.217 | 3.167 | 3.147 | 8.906 | 0.423 | 28.090 |
| CIFAR-100 residual | 0.305 | 19.269 | 4.775 | 4.968 | 14.503 | 0.218 | 44.037 |
| **All 64** | 2.036 | 60.977 | 16.892 | 15.787 | 45.950 | 1.010 | 142.653 |

## What these paths can establish

Among 4 confirmed starts, 0 had strictly decreasing training cross entropy at all 17 checks. The primary comparison only requires a decrease over ten updates. A chooses one threshold and time per start with no minimum accuracy. That selection favors drops. B uses separate images with the same weights, and all seeds reuse both panels. Other qualifying pairs were left untested. A confirmed drop alone cannot show that a fixed target was lost or that a selected schedule changed.

The [construction](../../notes/validation/QUADRATIC.md) concerns worst-case verification for a specific gradient descent system. These small AdamW networks can test whether the relevant behavior occurs. Their paths cannot establish computational hardness, population generalization or a speed advantage. Only 3,200 training images per task were used, without augmentation. Official test splits remained unused. Full training cross entropy was checked for finiteness. Individual validation logits were neither saved nor separately checked for finiteness. The [earlier timing experiment](../../pace/results/REPORT.md) failed its joint speed criterion.

## Audit of every selected pair

Counts are out of 1,000. Threshold k is chosen on panel A only. Loss is full training-subset mean cross entropy. A start with no selected pair still enters the primary denominator. See [all events](events.jsonl).

| Seed | Updates | k | A counts | B counts | Training loss | Confirmed |
|---:|---|---:|---|---|---|---|
| 84000 | 60–70 | 298 | 308 → 287 | 272 → 280 | 1.9410885 → 1.9299419 | No |
| 84001 | 150–160 | 388 | 401 → 374 | 363 → 377 | 1.6513839 → 1.6504227 | No |
| 84002 | 130–140 | 388 | 394 → 382 | 358 → 360 | 1.7237951 → 1.7063764 | No |
| 84003 | 40–50 | 254 | 269 → 239 | 259 → 230 | 2.0242545 → 2.0002719 | Yes |
| 84004 | 20–30 | 198 | 210 → 186 | 199 → 197 | 2.1722623 → 2.1132513 | No |
| 84006 | 50–60 | 271 | 281 → 261 | 264 → 247 | 1.9863469 → 1.9674969 | No |
| 84007 | 20–30 | 205 | 218 → 191 | 198 → 183 | 2.1008749 → 2.0872576 | No |
| 84008 | 130–140 | 354 | 364 → 343 | 351 → 336 | 1.7560190 → 1.7493463 | No |
| 84009 | 80–90 | 340 | 354 → 326 | 322 → 324 | 1.8326313 → 1.8016856 | No |
| 84010 | 30–40 | 255 | 260 → 249 | 255 → 258 | 2.0475749 → 2.0194272 | No |
| 84011 | 130–140 | 377 | 391 → 362 | 356 → 356 | 1.7278056 → 1.6845581 | No |
| 84012 | 150–160 | 387 | 400 → 374 | 392 → 400 | 1.6504262 → 1.6475032 | No |
| 84015 | 60–70 | 305 | 318 → 291 | 289 → 285 | 1.9001372 → 1.8900176 | No |
| 85000 | 120–130 | 354 | 360 → 348 | 335 → 372 | 1.7444390 → 1.6933973 | No |
| 85001 | 10–20 | 167 | 187 → 147 | 192 → 142 | 2.2142442 → 2.1076093 | Yes |
| 85003 | 30–40 | 248 | 258 → 238 | 260 → 225 | 2.0882094 → 2.0429081 | Yes |
| 85004 | 90–100 | 338 | 351 → 325 | 315 → 319 | 1.8131390 → 1.7713537 | No |
| 85005 | 40–50 | 245 | 263 → 227 | 200 → 231 | 2.0355278 → 2.0195641 | No |
| 85006 | 20–30 | 182 | 188 → 176 | 187 → 183 | 2.1531606 → 2.0728454 | No |
| 85007 | 110–120 | 339 | 354 → 323 | 331 → 311 | 1.7879753 → 1.7766127 | No |
| 85008 | 110–120 | 332 | 344 → 319 | 310 → 320 | 1.8139149 → 1.7866416 | No |
| 85009 | 70–80 | 313 | 322 → 303 | 283 → 286 | 1.8686681 → 1.8509734 | No |
| 85010 | 20–30 | 234 | 240 → 228 | 237 → 228 | 2.0448779 → 1.9726049 | No |
| 85011 | 100–110 | 344 | 350 → 337 | 322 → 317 | 1.8099221 → 1.7831298 | No |
| 85013 | 10–20 | 184 | 193 → 174 | 193 → 152 | 2.2152114 → 2.1128440 | Yes |
| 85014 | 90–100 | 350 | 357 → 342 | 317 → 315 | 1.8628650 → 1.8204709 | No |
| 85015 | 30–40 | 240 | 253 → 227 | 230 → 211 | 2.0692076 → 2.0495595 | No |
| 86007 | 120–130 | 82 | 91 → 73 | 97 → 90 | 3.8147869 → 3.7784515 | No |
| 86010 | 100–110 | 71 | 79 → 63 | 61 → 66 | 3.9654562 → 3.8987696 | No |
| 86011 | 120–130 | 75 | 88 → 62 | 70 → 75 | 3.8756323 → 3.8634963 | No |
| 86012 | 90–100 | 70 | 77 → 62 | 72 → 71 | 3.9587681 → 3.9140935 | No |
| 86014 | 140–150 | 81 | 92 → 69 | 83 → 90 | 3.7722756 → 3.7363000 | No |
| 87001 | 150–160 | 66 | 73 → 58 | 73 → 64 | 3.9826142 → 3.9505339 | No |
| 87003 | 130–140 | 68 | 75 → 61 | 68 → 75 | 3.8892633 → 3.8374001 | No |
| 87008 | 140–150 | 69 | 75 → 63 | 75 → 68 | 3.8657117 → 3.8400575 | No |
| 87012 | 130–140 | 68 | 76 → 60 | 68 → 65 | 3.9591163 → 3.9114378 | No |
| 87014 | 70–80 | 47 | 53 → 41 | 55 → 49 | 4.2151143 → 4.1576743 | No |

## Record integrity

Trajectory SHA-256 `517183c5e97bb035f675f031a20eb2ddb56cc84ee46e1c810f7ac996016a363d`. The [manifest](collection.json) records split and source digests. [Completion](complete.json) records the ordered batch size and hash. Each packed correctness vector reconciles with its reported count. All 64 starts were recorded in the planned order. No restarts or replacements occurred in this collection.
