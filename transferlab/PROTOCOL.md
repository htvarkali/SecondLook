# Could cheaper validation matter at 55% accuracy?

**Proposed development study. No collection is authorized by this file.** The coordinator must record two independent approvals of the same committed design and frozen code before starting. Check for holds first. Require two further independent reviews before releasing evidence. Preserve earlier studies, all starts and any partial receipts. A failure, interruption, mismatch or nonfinite value ends the collection for review. Log departures in [deviations](../notes/deviations.md). Never replace a seed, tune the target or repeat for significance.

The [earlier experiments](../plaincheck/NEXT.md) motivate testing a later accuracy threshold on a wider network. We predict that optimizing uniform prefixes alone leaves less than 5% of total time per verified hit to save on at least one of two grids. A failure to clear this threshold under favorable assumptions would argue against spending compute on a prospective timing trial of this variant.

## Data and training

Use only the verified local CIFAR-10 binary training archive via [images.load](../crossings/images.py). Permute canonical indices of each class in class order using one NumPy PCG64 stream seeded 70261, as in [the earlier split](../trial/live.py). Take these half-open ranges per class and concatenate class-major.

| Positions | Purpose | Total |
|---|---|---:|
| 0–1840 | Exclude earlier positions | 18,400 |
| 1840–3640 | Train | 18,000 |
| 3640–4240 | Development panel | 6,000 |
| 4240–4340 | Secondary development panel | 1,000 |
| 4340–4940 | Reserved, unused | 6,000 |
| 4940–5000 | Unused | 600 |

The loader verifies all training records. Only the three active blocks become model inputs. No official test examples are read. This is a new split relative to the cited CIFAR-10 partitions, with three starts sharing the data. The secondary panel measures accuracy at selected steps. It never determines a stop.

Use seeds 931000, 931001 and 931002 in order. Each seeds CPU initialization with PyTorch and a separate PCG64 stream producing successive shuffled epochs. Concatenate orders and take consecutive batches of 128 across boundaries. Map RGB bytes to FP32 via division by 127.5 and subtraction of one. No augmentation. For each width 32, 64 and 128 apply two bias-free 3×3 padded convolutions, each with batch normalization and ReLU, then 2×2 max pooling. Average the final 4×4 map and use a linear ten-class head. Train by cross entropy and AdamW with fixed learning rate 0.002, weight decay 0.01 and other defaults.

Run every start through 1,200 updates, even after a hit. From update 300 through 1,200 in steps of 100, freeze the current model in evaluation mode. Record one direct check of the development panel, all four forced paths below and a separate direct secondary check. A hit requires **at least 3,300 of 6,000 correct**. Replay the first such observation on the dense grid of all ten checks and separately on the sparse grid of updates 400, 600, 800, 1,000 and 1,200. Charge failures through the cap. No training decision uses these results.

## Timing and audit

Direct validation uses the panel in its original order. The other four paths each regenerate the same fresh uniform permutation for that checkpoint using PCG64 seeded by training seed + 10,000 × update. Eager gathering transfers all indices and gathers the entire panel before scoring the first 1,536. Deferred gathering transfers and gathers only the prefix and, on completion, separately transfers and gathers the remainder. Force each implementation both to reject after the prefix and to complete, irrespective of the prefix count. These prices include order generation, ID transfer and gathering. No history is retained. No operational screening rule runs here.

Use the same contiguous 512-image subbatches and final remainder on every path. For each stage, concatenate logits on device, transfer FP32 logits and labels together once and validate finiteness on host. Count the first maximizing class as predicted. Include mode setting, inference, host waits, counting and big-endian bit packing in each synchronized path timer. Complete screens incur both stage reads. Store every correctness vector and count. Compare every permuted bit with the corresponding direct bit in the reconstructed order, including the prefix of forced rejections. A single difference invalidates the comparison. This checks observed decisions only. Order invariance for unseen draws remains an assumption.

Within each start the five paths follow shifted rows of (0, 1, 4, 2, 3), each followed by its reverse. Each occupies every position twice overall and once on the sparse grid. Every ordered pair of distinct neighbors occurs twice overall. Secondary checks always follow primary timing and parity checks.

Record synchronized nanoseconds for setup, each incremental training interval including the finite-loss check, each path and the whole start including audits. Record full session cost including synthetic warm-up, loading, all post-hit work and receipt writes. These costs include development overhead. Separately disclose external cold costs such as environment preparation, archive acquisition and process startup if incurred. No timing includes a paid service. Preserve the device, OS, library versions, thread count, source and data fingerprints and disclose power or contention conditions when known. A replication on another device is a separate series. Never pool devices.

## Decision before collecting

Use mean prices across **all 30** checkpoints for each of the five paths, including observations after the first hit. For each grid separately let S be the number of detected starts, L the number of charged checks, U the sum of training increments through each stop or cap and F the mean direct price. The reference cost is W = U + LF. Show the sum using each observed direct price too. Report all starts, first hit or failure, full and secondary accuracies, success fraction, total time, time per verified hit and time spent monitoring. Disclose setup and development costs separately. Omitting setup from W favors the screen. With zero hits the ratio is undefined and the gate fails.

Apply the [shared-budget oracle](../synthesis/THEORY.md) to the single length 1,536 and direct validation. Use a fresh uniform prefix, one count look and shared rejection risk at most 1% per passing checkpoint, averaging over the direct choice. Give the oracle the true failure count K at each charged failure. Use the maximum expected saving H(K) over valid mixtures and the cheapest complete price m including direct at true hits. With common measured prices the largest modeled fraction of total time per verified hit saved solely by changing validation is

$$
\frac{\sum_{\text{charged failures}} H(K) + S(F-m)}{W}.
$$

The denominator includes failed starts. Perfect advance knowledge makes this a ceiling within the stated model. It excludes changes to training, identity-based sampling and the grid. It is sensitive to price noise, hardware, the three starts and the assumption that replay preserves the trajectory. The instrumented run gives no live speedup estimate.

Report eager and deferred prices and ceilings. The **deferred** path must reach at least 5% modeled benefit on both grids with at least two of three starts hitting on each. Otherwise retire this variant on this setup. Even a pass only motivates a separate design with fresh starts, an untouched panel, a fixed deployable rule and the stronger viable full schedule chosen before evaluation. No follow-up training is authorized.

## Reproduction

From the repository root use Python 3.12 and the project dependencies. Synthetic CPU checks require no archives.

```sh
export PYTHONPATH=crossings:transferlab:synthesis
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest test_run_transfer test_analysis
```

Only after both approvals, use a clean checkout at the agreed revision. Supply its full ID, the local archive directory and a new external output directory. The designated run uses native MPS on the available Apple M1 with one PyTorch CPU thread. Independent reruns can use CPU or CUDA by specifying the device and reporting hardware and cold costs.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python -B transferlab/run_transfer.py \
  --device mps --cifar "$CIFAR" --out "$OUT" --freeze "$APPROVED_COMMIT"
```

The runner verifies source bytes against the named commit. That check cannot authenticate review decisions. Archive `attempts.jsonl` and `session.json` together. Each completed start is flushed immediately. The session receipt exists only after all three complete. Reconstruct the decision from the frozen checkout with `python -B transferlab/analyze.py "$OUT"`.
