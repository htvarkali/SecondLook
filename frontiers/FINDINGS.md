# Findings after manuscript integration

This append-only record distinguishes new exploratory questions from the frozen image result and the separate Wine test. Each reviewed entry will point to the corresponding evidence and record what the comparison changed.

## Round 1: can one direction make the other unnecessary?

Evidence: [prior criterion](NEXT.md), [replay note](results/probe-1/NOTE.md), [counts](results/probe-1/probe.csv), [timing report](../impact/results/REPORT.md) and [time components](../impact/results/summary.csv).

### Verdict on the prior criterion

The criterion required one fixed order to skip the second direction on at least 8 of 31 remaining Letter starts and 2 of 6 on ISOLET, with every paid action preserved. The recorded counts **pass it in both orders**.

| First direction | Letter skips | ISOLET skips | Letter calls | ISOLET calls |
|---|---:|---:|---:|---:|
| Gradient | 10/31 (32.3%) | 3/6 (50.0%) | 124 to 104 | 24 to 18 |
| Noise | 10/31 (32.3%) | 2/6 (33.3%) | 124 to 104 | 24 to 20 |

Agreement with the paid action is recorded as 32/32 gated Letter starts and 28/28 gated ISOLET starts in each order. The two orders reuse the same starts. Agreement means the frozen forest's action was preserved, not that the action was good for training.

Letter saves 16.1% of the calls left after the existing certificate. ISOLET saves 25.0% with gradient first and 16.7% with noise first. The cheap certificate had already settled 1 of 32 Letter and 22 of 28 ISOLET gated starts.

### Limits

- The outcomes were reused after timings and certificate counts had been seen. This is exploratory.
- ISOLET has 6 remaining starts. Noise first is exactly at the threshold, so one fewer skip would fail it. Gradient first leads by one start, which does not establish a better order.
- Each task has one split and one fitted policy. The counts do not show that one direction carries the information in the other. Rare splits on the omitted pair or a margin already far from zero could also explain a skip.
- This review read the released files and code. It did not rerun the replay.

### Why training speed differs

The replay trained nothing and timed nothing. The speed figures come from the earlier run, which measures total elapsed time divided by solves.

- Letter: Certified and Continue used almost the same total time (2618.5 and 2618.9 ms), but solved 39 and 44 of 64. Certified therefore took 67.14 ms per solve against 59.52, a reduction of -12.8% (95% paired percentiles -21.5 to -7.4).
- ISOLET: Certified solved 42 against 43 for Continue, at 88.96 and 87.42 ms per solve. The interval for the reduction (-6.6% to 3.2%) spans zero.
- Ordering preserves actions, so it cannot recover those solves. As trace accounting only, removing all recorded observation, screening, check, probe and paid prediction time from Certified leaves 63.03 ms per solve on Letter, still above 59.52, and 85.12 on ISOLET, below 87.42. The second figure is not an attainable speedup, since the decisions need those observations.

The direct saving from ordering is likely small. If each direction cost half of Certified's recorded probe time per purchase, 10 Letter skips would save about 9 ms of 2618.5 (0.4%) and 3 ISOLET skips about 5 ms of 3736.3 (0.1%). This split was not measured and ignores extra tree traversal. The gradient direction reuses a gradient already computed for the cheap features.

These estimated savings are small next to the 95% paired interval widths observed for Certified against Selective, about 3.5 points on Letter and 4.1 on ISOLET ([contrasts](../impact/results/contrasts.csv)). Those intervals do not compare ordered acquisition with Certified, so how sensitive a timed repeat would be to ordering remains unknown.

### What this changed and the next control

Fewer calls are possible on these records. Faster training remains unshown.

The next control should test whether the first direction is needed at all. On the same 31 and 6 starts, apply one prespecified tighter bound that uses only cheap features, keeping the same guard and requiring the same paid actions. It changes the work from one or two directions to none when it succeeds. To match gradient first in directions saved (10 and 3), it must settle at least 5 Letter and 2 ISOLET starts. If it does so on both tasks, ordering has not shown an advantage over better checking. Fix the bound, traversal budget and criterion in a separately reviewed design before computing. Its own runtime must be measured before any speed claim.

A later timed study needs fresh starts and fixed rules for Continue (normal training), Selective, Certified and the chosen reduced-measurement controller. Gradient first would have to be named in advance. Report solves, total time and time per solve against Continue on each task, with all failures charged. A gain over Certified alone would not show a gain over normal training. Changing which starts stop is a different policy question and needs its own test. No new computation or cohort is authorized by this entry.

## Round 2: how much can a static schedule improve on Tail or Dense?

**ISOLET refutes the [prediction](NEXT.md).** At frozen prices, Tail ties the constrained minimum on Letter and exceeds it by 0.5142% on ISOLET. Dense costs more on both. The ISOLET winner simply starts Tail one check earlier.

### What the search bought

The [probe](results/probe-2/NOTE.md) used 192 previously released [shadow paths](../pace/results/shadow.jsonl) per task. All 32,768 static masks check at 0 and, if still running, 80. Dense also checks every five updates in between. A miss or delay relative to the first Dense hit counts once against the 5% cap, allowing 9 disagreements on Letter and 6 on ISOLET.

The [counts and costs](results/probe-2/probe.csv) charge failures through 80. Units per hit equal (updates + p × visited checks) / detected hits. The [frozen](../pace/results/freeze.json) check prices in update units were 285984/512712 on Letter at learning rate 0.012 and 1249646/2264614 on ISOLET at 0.003. Ties use exact costs before rounding. Excess is relative to the constrained minimum.

| Task and mask | Updates | Checks | Hits | Misses | Delays | Units/hit | Excess |
|---|---:|---:|---:|---:|---:|---:|---:|
| Letter Dense 32767 | 8390 | 1870 | 192 | 0 | 0 | 49.1305 | 7.1743% |
| Letter Tail 32704 | 8400 | 720 | 192 | 0 | 1 | 45.8417 | 0% |
| Letter minimum 1984 | 8400 | 720 | 192 | 0 | 1 | 45.8417 | 0% |
| ISOLET Dense 32767 | 14085 | 3009 | 123 | 0 | 0 | 128.0115 | 6.2868% |
| ISOLET Tail 31744 | 14160 | 1104 | 122 | 1 | 2 | 121.0590 | 0.5142% |
| ISOLET minimum 32256 | 14105 | 1285 | 123 | 0 | 1 | 120.4397 | 0% |

On Letter, mask 1984 checks from 35 through 55 in steps of five before the final endpoint. Tail continues every five through 80, but those extra checks go unvisited. The smaller mask wins only the display tie. On ISOLET, adding step 50 to Tail's suffix starting at 55 costs 181 more checks and saves 55 updates. At the development price the total modeled work rises, yet recovering one hit lowers work per hit. The winner also has fewer disagreements. Endpoint-only monitoring fails the cap with 192 disagreements on Letter and 101 on ISOLET, including 51 lost hits on ISOLET.

### Price sensitivity

Both schedules meet the cap across the [hypothetical prices](results/probe-2/probe.csv). Percent excess over the constrained minimum is descriptive only.

| Updates/check | Letter Tail | Letter Dense | ISOLET Tail | ISOLET Dense |
|---:|---:|---:|---:|---:|
| 0.05 | 0.006 | 0.569 | 1.222 | 0.542 |
| 0.25 | 0 | 3.234 | 0.888 | 2.849 |
| 1 | 0 | 12.500 | 0 | 11.079 |
| 4 | 0 | 40.691 | 0 | 39.474 |
| 16 | 0 | 92.319 | 0 | 93.951 |

At 0.05 Dense beats Tail on ISOLET, though neither attains the minimum. At 4 and 16 Tail ties the constrained minimum on both tasks. Removing the cap at 16 would favor masks that delay 142 Letter hits and miss 4 and delay 19 on ISOLET.

### Does a practical improvement survive?

**No reliable speedup was established.** The earlier [timing study](../pace/results/summary.csv) used rate-matched Dense as the control. Original changes Letter's rate to 0.003. The table gives percent reductions in elapsed time per solve versus Dense, with [paired 97.5% intervals](../pace/results/contrasts.csv).

| Schedule | Letter | ISOLET |
|---|---:|---:|
| Repaired | 7.684 (−25.777 to 30.545) | 3.308 (−9.831 to 14.489) |
| Tail | 16.911 (−0.379 to 32.450) | 1.899 (−13.059 to 14.034) |
| BestMask | 12.080 (−5.425 to 26.150) | 14.999 (7.374 to 22.288) |
| Robust | 10.091 (−16.115 to 29.307) | 8.352 (0.768 to 15.242) |

Only Repaired was [primary](../pace/PROTOCOL.md#primary-decision). Both intervals span zero and ISOLET falls short of 5% savings. Both tasks pass the disagreement and accuracy checks (mean secondary accuracy changes of +0.000138 and +0.000200 on common solves).

BestMask and Robust have positive descriptive intervals on ISOLET only. All four match Tail's observed work and detections on both tasks and share mask 31744 on ISOLET. Even Repaired versus BestMask there gives −13.754% (−27.394 to −3.150%). Timing differences between identical schedules cannot identify a better rule. The study never timed mask 32256 on ISOLET.

The [break-even identity](../pace/THEORY.md) explains why fewer checks alone cannot settle timing. On ISOLET, Repaired [saved 2362.376 ms](../pace/results/REPORT.md) in validation, offset by 1007.901 ms of extra other time and a 268.953 ms lost-solve charge. Even the positive point savings would need 1240 Letter or 3539 ISOLET solves to repay additional development at stationary rates.

The [update price](../pace/policy.py) uses the rounded median of (elapsed − validation time) / 80 over 64 fit paths per task. This spreads per-start setup across updates as if it scaled with run length. Fixed prices ignore timing variation and exclude development and fitting costs. Evidence covers two tasks with fixed panels, one model and training setup, and one timing machine.

Searching and scoring the same paths bounds only static masks in hindsight. The cap ignores delay length and secondary accuracy. Under exchangeability the [95% first-hit guarantee](../pace/THEORY.md) averages over calibration and a new Dense success for each prespecified family separately. It does not cover the hindsight winner or a particular fitted rule. A practical claim needs fresh timing against Tail and rate-matched Dense with schedules fixed in advance.

## Round 3: does the saving survive cheaper validation?

**Not in all four settings.** The [probe](results/probe-3/NOTE.md) reprices recorded validation time at one quarter. Multi (the three-look screen) must cost at least 5% less per solve than the cheaper dense control, chosen start by start, with matching stops and scores. It passes in 2 of 4 cells, the two residual networks, as the [point prediction](NEXT.md) said. That forecast used previously seen totals. The [original joint rule](../trial/results/REPORT.md) had already failed, and stays failed.

| Data and network | Hits / 16 | Saved, full price | Saved, quarter price | Saved, free | Lowest price share with 5% saved | Expected first-hit misses |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 16 | 25.62% | 4.78% | −16.48% | 0.254 | 0.027 |
| CIFAR-10 residual | 16 | 33.31% | 12.06% | −8.89% | 0.142 | 0.046 |
| CIFAR-100 plain | 16 | 19.58% | −4.23% | −28.15% | 0.430 | 0.076 |
| CIFAR-100 residual | 2 | 45.83% | 14.86% | −16.74% | 0.148 | 0.0097 |

The price shares round the exact [intervals](results/probe-3/probe.csv). With free validation Multi costs more than the reference in every cell. These reference savings differ from the original ones, which used the mean control.

After seeing all arms: one cached order (reuse) clears 5% at quarter price in all four cells (9.58% to 18.13%). This arm was outside the decision rule and establishes nothing confirmatory.

This [repricing](../trial/TRANSFER.md) holds stops, paths and all other clocks fixed. It does not show transfer to a smaller panel, other batching or synchronization costs, or faster hardware. The miss sums apply to the recorded binary predictions under a fresh uniform order. They are not observed misses, say nothing about changed training paths or other tasks, and are vacuous for starts with no dense hit.

### When simpler monitoring wins

In the [same live trial](../trial/FINDINGS.md), a late start with full checks had lower observed cost per solve than Multi in all four cells: 422 against 509 ms, 1,000 against 1,056, 939 against 1,051 and 9,936 against 11,350. All four paired intervals include zero. It matched every dense stop, using historical start times supplied free. Pooled, it took 10.7% less total time than Multi. Periodic checking took less pooled time still (though not in every cell) but delayed 22 of 47 common successes and lost three more.

The separate [late-start study](../late/results/REPORT.md), at low targets of 486 and 117 correct out of 6,000, is not part of probe 3.

| Task | Screen saved vs mean late control, 97.5% interval | Screen / stride ms per solve | Delayed by stride | Restricted-rule image ceiling | Linear-price projection |
|---|---:|---:|---:|---:|---:|
| Noisy CIFAR-100 | 4.86% [−8.28, 16.60] | 653.6 / 640.4 | 10/16 | 20.71% | 4.50% |
| Tiny ImageNet | 6.50% [0.48, 12.07] | 851.5 / 776.7 | 6/15 | 28.40% | 11.52% |

Its joint test failed. Stride (checks half as often) lost no hit, but its intervals against the screen include zero ([−10.39, 5.96] and [−19.73, 1.17] percent saved by the screen). The two nominally identical controls differed by 2.85% and 1.81%. On Noisy CIFAR-100 the screen's recorded update time was 0.47 s below the control mean for equal updates, more than its 0.17 s validation saving, so clock variation may account for much of the point estimate. Against the first control alone the Tiny interval crosses zero. Charging calibration once per arm lowers savings to 2.30% and 3.31%.

The [ceiling](../late/THEORY.md) is exploratory and covers a restricted class. Rules reject only at multiples of 512, decide from the correctness bits seen so far within that check (private coins allowed), and carry nothing between checkpoints. Fixed predictions are uniformly ordered, every claimed hit is fully verified, and premature rejection has probability at most 1% for every passing count. Without that risk limit, rejecting at once would exceed both ceilings. The percentages are expected images saved as a share of 6,000 times the original tail checks through first hit or horizon; recovery costs after a missed hit are omitted. The computation is floating point and the projection prices images linearly. Neither bounds measured speed, and no priority is claimed.

The later [sync study](../syncstudy/FINDINGS.md) times changed code on fresh starts. Its results are not pooled with the post-hoc repricing above; its joint test also failed.

### Ordering proofs

The [chronological results](../trial/order/README.md) bound missed qualifying visits over arbitrary fixed correctness vectors. Reading the proofs of Results 1 and 2 found no error, and exact brute force agreed with Result 1 at 5 to 8 times and Result 2 at five small sizes. Other results and the cited external sources were not rechecked. At 16 times, three qualifying visits and a 1% screen, the tabulated gain is at most 0.000072 expected missed visits per run. This says nothing about elapsed time.

### Next: price the extra decisions

Before manuscript integration, run the separately reviewed [sparse-decision test](../late/SPARSE.md). Its matched baselines are the deployed single check at 3,584 images and the full late control with no intermediate decision, on the same starts, targets, paths and prices. The rule selected on development paths must project, on each task, savings strictly above both zero and the single check, or the case for more decisions fails. A many-look schedule needs this because, on synthetic inputs and one device, extra decisions cost 2.09 and 1.83 ms in the packed version, against model break-evens of 0.41 and 0.70 ms. A projected pass would only motivate a fresh timed comparison, with stride reported separately because it can delay hits.
