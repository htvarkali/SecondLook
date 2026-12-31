# Checking a validation rule on two processors

[Manuscript](../MANUSCRIPT.pdf) · [Results and intervals](REPORT.md) · [Study design](PROTOCOL.md) · [Frozen choices](development/freeze.json)

Move found every first hit. It beat full validation and tuned uniform inspection on both models and both CPUs. It failed the stronger comparison in all four cells. If any later hit was acceptable, a delayed policy was fastest in each cell. The model, panel and seed choices are shared across processors.

## Inspect the experiment

| Stage | Public record |
| --- | --- |
| Before real-data training | [Design commit](https://github.com/htvarkali/SecondLook/commit/31c56b6ccee37e2ccb99876f8111ce6959535024) |
| Before either evaluation | [Choices and pilot receipts](https://github.com/htvarkali/SecondLook/commit/11f08b32aae7ee15f8d646a2cf90a04fccf2379e) |
| Evaluation | [M1 session](results/local/session.json) and [Linux conformance run](https://github.com/htvarkali/SecondLook/actions/runs/52935323813) |
| Measured clocks and checks | [Public evidence commit](https://github.com/htvarkali/SecondLook/commit/d7cba8be621e3562a8535a8ef6db8beacbec2e61) |

The reporting code, figure and later theoretical results supplement the frozen comparison. The new theory concerns an idealized game. The trained policy uses stable ordering and a learned initial ranking. It does not assume a known cap on lost errors.

## Offline replay

Use Python 3.12, CPU PyTorch 2.16 and NumPy 2.6. Figure generation also uses Matplotlib. Run these commands from the repository root. Replay reads only the numerical receipts and source files. No model training or downloads occur.

```sh
python -B -m unittest discover -s synthesis/scale
python -B synthesis/scale/replay.py --refit synthesis/scale/results/local synthesis/scale/results/ci
python -B synthesis/scale/report.py --check
python -B synthesis/scale/diagnose.py
python -B synthesis/scale/pricing.py
python -B synthesis/scale/figure.py
```

Each compressed record contains one matched group of nine trials, full-panel error bits, differences on observed subsets, checksums, initial ranking margins, table costs and separate clocks. The [auditor](audit_scale.py) reconstructs orders and decisions, compares with the full trajectory and sums all charged clocks. The [replay](replay.py) checks source and input signatures, timestamps, the pilot fit, all 36 groups per CPU and both endpoints. The records cannot prove the physical clocks or reconstruct all raw logits. The single-threaded runs used shared computers without exclusive access. Ordinary background applications were active on the Mac.

The bootstrap conditions on one panel, table charges, and hardware. It resamples paired starts across the two blocks. It does not pool the processors. The statistical rules' 1% risk statement requires the ideal permutation assumptions in the protocol. It is not a family-wide guarantee across repeated starts.

## What the theory predicts

- [Ordering and prices](MOVE.md) proves that the earliest sufficient set of errors is invariant to overshoot at batch boundaries. This permits optimizing every fixed partition without rerunning training.
- [Replacing old errors](REPAIR.md) derives the minimax search cost, a strict advantage over randomized fixed orders at intermediate caps under unit prices, and a quota policy for two different item prices.
- [Batching](BATCH.md) gives an exact criterion for one lost witness and cost bounds for general caps. Run `pricing.py --exact` for rational output. The probabilities and caps in the price illustration are hypothetical.

The [post-study diagnostic](diagnose.py) uses archived Full predictions to compare the decisive ranks for the two exact orders after the anchor. No evaluation paths went into the frozen policies. At each grid cut it counts unresolved checks, including checks that eventually pass. Equal nonnegative prices on the same edge permit the following comparison of the two independently optimized partitions.

| CPU and model | Checks | Maximum order saving allowed by the count bound | At common M1 contiguous pilot prices | Measured Fixed minus Move, checking and ordering (ms/hit) |
| --- | ---: | ---: | ---: | ---: |
| M1 pooled | 103 | 0% | 0% | −1.499 |
| M1 two segments | 102 | 1.587% | 0.235% | 1.270 |
| EPYC pooled | 103 | 0% | 0% | −1.379 |
| EPYC two segments | 102 | 1.538% | 0% | −0.620 |

The last column uses actual clocks and different memory layouts. The bound applies only to the preceding price model. Even where Move saved time relative to Fixed on the complete path, the majority of that difference came from training and setup. See the paired intervals in the report.

## Recollect outside the archived study

Use a clean checkout. The [manual workflow](../../.github/workflows/scale-check.yml) records the Linux wheel hashes and environment. The [loader](network.py) pins the original AG News training CSV by SHA-256. The official test file is never read. Supply the training CSV locally with `--data` or omit the option for a checksum-verified download. Do not overwrite the original receipts. The local evaluation command below repeats the published choices with new clocks. It is a software reproduction using the same seeds.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B synthesis/scale/bench.py local --out /tmp/secondlook-repeat \
  --anchor 3d6ae07d8495c274f5dad26f6760c7077eab1245c52c544678c566903b3f7020
python -B synthesis/scale/replay.py /tmp/secondlook-repeat
```

For independent development use `bench.py develop --out /tmp/secondlook-pilot` with the same environment. New measured tariffs can change the selected rules. To check the original hosted log while it is retained, run the commands below. The committed copy under `results/ci` is sufficient after logs expire.

```sh
gh run view 52935323813 --repo htvarkali/SecondLook --log > /tmp/secondlook.log
python -B synthesis/scale/restore.py /tmp/secondlook.log /tmp/secondlook-ci 11f08b32aae7ee15f8d646a2cf90a04fccf2379e
python -B synthesis/scale/replay.py /tmp/secondlook-ci
```
