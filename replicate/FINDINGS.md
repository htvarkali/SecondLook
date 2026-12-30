# Residual replication on fresh starts

**The time savings replicated descriptively. The prespecified two-task test failed.** Full late validation produced 17 hits on Tiny ImageNet. The minimum was 18. Keep all attempts and the original target. This result supersedes the exploratory timing estimates for the same architecture and device.

[Protocol](PROTOCOL.md) · [All policies](results/REPORT.md) · [Exact statistics](results/analysis.json) · [All 432 receipts](results/attempts.jsonl) · [Block and rejection checks](BLOCKS.md)

| Residual CNN | Hits per arm | Full ms/hit | Joint ms/hit | Saved, nominal 97.5% paired interval | Faster starts |
|---|---:|---:|---:|---:|---:|
| Noisy CIFAR-100 | 32/36 | 1,277.50 | 1,084.27 | 15.125% [12.611, 17.676] | 35/36 |
| Tiny ImageNet, 32 × 32 | 17/36 | 3,381.88 | 2,645.15 | 21.785% [19.577, 23.870] | 36/36 |

**Why faster?** Joint scored 981,712 instead of 1,602,000 images on noisy CIFAR and 1,660,000 instead of 2,916,000 on Tiny. Reads rose from 267 to 430 and 486 to 783. These counts explain where work changed. They cannot assign milliseconds to a single cause. The update totals were identical across policies. On Tiny, 19 of 36 starts per arm spent the entire budget without a hit. A large saving on a workload with many failures says little about a workload where most starts succeed rapidly.

**Strong controls.** Joint saved 4.040% [2.186, 6.253] and 4.093% [1.199, 7.474] over the earlier fixed order. Its advantage over two looks was 1.620% [−0.153, 3.468] and 2.414% [0.227, 5.014]. Against flexible stopping on a fixed order it was 3.135% [−0.088, 8.487] and 2.044% [−0.830, 4.808]. The additional criterion fails independently of Tiny's hit count. The comparison holding the rejection envelope fixed, adaptive versus flexible, spans zero on both tasks. There is insufficient evidence to attribute savings specifically to selecting the next length.

**Audit.** All six arms agreed within each of 72 starts on success, stop and secondary count. There were 294 full confirmations and 138 failed attempts through update 240. No first hit, later observable hit or terminal pass was rejected. There were no unresolved observed rejections. Replay found no conflict across 16,135,488 overlapping prediction positions. These counts cannot empirically confirm a 1% upper bound. The [risk argument](../readcost/CAP.md) requires independent uniform ordering and prediction invariance.

**Sensitivity.** Omitting one balanced six-start block at a time leaves joint savings versus full between 14.003% and 15.945% on noisy CIFAR, and 20.560% and 22.411% on Tiny. The [additional script](sensitivity.py) reads the released receipts. Run `python -B replicate/sensitivity.py replicate/results` after the frozen replay. This post hoc diagnostic leaves the original decision unchanged.

The session took 558.12 seconds. The clock includes failed attempts, training, validation and decisions, excluding loading, synthetic warm-up, offline search, terminal audits and writing. Intervals are pointwise and conditional on one Apple M1, fixed data, a selected architecture and low early targets. No inference about mature performance, population accuracy, cross-device speed or universal superiority follows.
