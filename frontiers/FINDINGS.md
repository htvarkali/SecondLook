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
