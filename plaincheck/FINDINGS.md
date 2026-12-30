# Faster full checks explain most of the plain CNN gain

[Design](PROTOCOL.md) · [Timing table](results/REPORT.md) · [Exact results](results/analysis.json) · [All 432 attempts](results/attempts.jsonl) · [Block checks](BLOCKS.md) · [Conditional power](POWER.md)

**We reduced measured time per verified hit against the previous optimized full late-start on both tasks. The two-task criterion failed.** On noisy CIFAR-100, the required 5% saving was larger than the observed 4.478%. Tiny ImageNet passed with a 6.028% saving. The practical default for another experiment on this device is packed full validation. We found no clear extra time benefit from revisiting previously correct images.

![Paired savings for both experiments](compare.png)

## Where the gain came from

The reference uses stock AdamW, an optimized device classifier and groups of at most 512 validation images. Flat packs AdamW into one vector. Packed also runs one forward per full panel. The screens share both optimizations and run one forward per requested chunk. Each cell reports milliseconds per full-panel hit. Savings and nominal 97.5% paired intervals compare to the stock reference, except in the last row.

| Plain CNN | Noisy CIFAR-100 | Tiny ImageNet at 32 × 32 |
|---|---:|---:|
| Previous optimized full late | 387.662 | 488.659 |
| Flat optimizer alone | 376.250 · 2.944% [0.507, 5.707] | 482.892 · 1.180% [−0.433, 3.038] |
| Packed full | 370.302 · 4.478% [2.604, 6.363] | 459.202 · 6.028% [4.300, 7.733] |
| History | 369.893 · 4.584% [1.962, 7.429] | 460.220 · 5.820% [1.952, 8.873] |
| History relative to packed full | 0.111% [−2.710, 2.764] | −0.222% [−3.921, 2.496] |

Packing plus wider batches won 32 of 36 paired clocks on noisy CIFAR and 31 of 36 on Tiny. The incremental difference for wider batches relative to flat was 1.581% [−0.547, 3.534] and 4.906% [3.547, 6.273]. These two differences describe the linked sequence of changes. The design leaves their interaction with a stock optimizer unidentified.

The [block analysis](BLOCKS.md) drops each six-start block once. Packed savings versus stock stayed below 5% on CIFAR (3.657% to 4.844%) and above 5% on Tiny (5.335% to 6.598%). History versus packed changed sign on each task. The development-selected fixed screen had the lowest observed Tiny mean at 447.623 ms. Its advantage over packed full was 2.522% [−0.551, 5.511]. Choosing a winner separately on each task after seeing times would overstate the evidence.

All six policies solved all 36 starts per task. Stops, final weight digests, canonical bits and secondary counts agreed within each start. Across 10,957,920 overlapping positions there were zero conflicts. All 367 truncated checks were resolved, with no first, later or terminal pass rejected. The 1% [risk argument](THEORY.md) relies on assumptions that cannot be verified by zero misses alone. The 222.61-second session included shared loading, warm-up, writing and terminal audits outside the deployment timer.

## Why did a more informative screen fail to save time?

History checked 13.70% and 18.23% fewer images than packed full but raised the scoring reads from 97 to 161 and from 212 to 328. It required a fresh permutation and gather at every scheduled step. Against fresh, which also reorders every time, history avoided just 7,248 and 12,080 images across 36 starts, three and five extra early exits. Its timing intervals against fresh cover zero.

[Conditional one-step power](POWER.md) integrates over the randomness of the next check while holding each observed history fixed. On failing checks after the initial one, the predicted rejection probability rose from 43.319% to 50.872% on CIFAR and from 46.827% to 53.372% on Tiny. On passing checks the probability of an incorrect rejection declined slightly in both cases. Only one of 176 eligible failures met the sharp condition for rejection under every order. The [earlier full histories](ARCHIVED.md) also predict a benefit. Their prior correct IDs are all observed, unlike the partially observed histories in the live experiment. Neither calculation is an end-to-end outcome model.

With equal hits, subtracting 95% of packed time from history time and dividing by 36 gives the additional saving per start required for the 5% point target. The gaps were **18.106 ms** and **23.978 ms**. Against stock, packed full itself was 2.023 ms per start short on noisy CIFAR. This arithmetic keeps all clocks intact.

## How much room is left?

The following checks are post hoc. Both use separate synthetic measurements and constant prices. Neither changes a primary decision.

* [Forced paths](THRESHOLD.md). With 97 CIFAR checks and 36 required hits, at most 61 checks can exit early without changing outcomes. Even if reordering costs nothing, a perfect 3,584-image screen that always looks first reaches at most 3.83% savings at the measured prices. Granting an oracle free bypass of the screen at hits raises this to 4.75%. The same arithmetic leaves more room on Tiny.
* [Uniform one-look bound](ENVELOPE.md). Even allowing an oracle to choose among 11 lengths and full validation at each check, the [estimated ceiling](ORACLE.md) is 2.491% on CIFAR and 5.917% on Tiny under the specified conditional validity and price model. This uses another measurement session and a stronger statistical restriction. It cannot exclude multi-stage methods, informative sample selection, different kernels or other workloads.

The task is to detect an early threshold on a fixed panel. Final secondary accuracy averaged only 7.971% and 1.881%. There is no evidence here of improved learning, mature accuracy or transfer beyond one Apple M1. Selection, shared panels and clock drift limit generalization. The [residual experiment](../replicate/FINDINGS.md) ran separately on a harder-to-solve workload. Cross-session time differences cannot establish a causal architecture effect.

[Next research questions](NEXT.md) cover cheaper partial gathers, model limits and transfer.

## Reproduce the diagnostics

First follow the [protocol](PROTOCOL.md) to reproduce the frozen numerical decisions. Use the same environment for these commands. The figure also needs Matplotlib. The scripts read the saved post hoc prices by default. Only `grid_probe.py` and the optional `--measure` mode of `stage_cost.py` collect new synthetic timings. Direct any new output outside the repository.

```sh
python -B plaincheck/archived.py
python -B plaincheck/stage_cost.py
python -B plaincheck/oracle.py
python -B plaincheck/compare.py /tmp/paired-comparison.png
```
