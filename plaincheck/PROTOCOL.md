# Separating training costs from validation costs on a plain CNN

## Purpose and decisions

Can we beat the previous optimized late-start implementation **on the same problem**? Does history-informed screening also beat full checking when both have the faster training implementation? The [earlier plain failure](../readcost/FINDINGS.md) stands. This follow-up changes the optimizer implementation and validation batch size and measures the additional effect of a new validation rule. It preserves the training method, examples, task definitions, targets, frequencies and full confirmation.

1. **Primary systems hypothesis.** Packed full with one forward per read beats stock full on both tasks. Packing may save repeated optimizer work. It can also lose to gradient concatenation and nonzero tensor offsets. We require the comparison below to pass independently on each task.
2. **Added validation value.** Conditional on the primary pass, history must also pass against packed full and against stock full on both tasks. This is a stronger joint criterion. We expect the condition to be difficult because the plain network has few checks and the reference already avoids training waits. Report all contrasts even when this fails.
3. Comparisons with fixed, flat and fresh are descriptive. In particular history versus fresh measures the net effect of prioritizing previously correct IDs and changing the cutoff, including overhead. Flat versus full isolates optimizer packing. Packed versus flat isolates larger validation batches under packing. A positive result relative to stock full alone does not identify a screening gain.

## Controls and one-time cohort

Use [the existing plain architecture](../crossings/training.py), development split and [measurement window](../readcost/PROTOCOL.md) on this local MPS device. The noisy CIFAR-100 check needs 486 of 6,000 correct from update 140. Downsampled Tiny ImageNet needs 117 of 6,000 from update 100. Monitor every ten updates through 240 in all arms. Each success requires all 6,000 predictions. A failure pays through update 240. Terminal checks on the canonical panel, weights and 2,000 secondary images are audits only. Shared loading, synthetic warm-up, boundary compilation, offline design and writing are outside per-attempt costs. Include model initialization, permutation, gather, fitting, packing, concatenation, validation, host decisions and waits inside each attempt. Record audit time separately.

| Arm | AdamW | Validation |
|---|---|---|
| full | Stock | Exact earlier [optimized full late](../readcost/read_live.py) |
| packed | Flat | One 6,000-image forward for each full check |
| fixed | Flat | Same development-selected fixed order and mixture as [previously frozen](../readcost/policies.json) |
| flat | Flat | Original full check in batches of 512 to isolate optimizer packing |
| fresh | Flat | Same one-look test with a fresh permutation and gather at each check |
| history | Flat | Fresh first check, then [revisit observed correct IDs](THEORY.md) before sampling the complement |

All starts use FP32 AdamW with learning rate 0.003, weight decay 0.01, identical minibatches and default remaining options. [Packing](packed.py) exposes views of one continuous parameter vector to the forward pass and concatenates dense gradients in parameter order. Every parameter must have a gradient. In exact arithmetic all coordinates follow the same update because all hyperparameters and step counters coincide and the moments are coordinatewise. This does not cover sparse gradients, multiple groups, skipped parameters, tied parameters or unequal step counters.

[The synthetic comparison](parity.json) checks alternate native optimizer modes and packing against stock after each of 20 updates at each output width. This is a numerical diagnostic only. During warm-up require packed and stock weights and both moments to be byte identical after each synthetic update, plus identical endpoints across all arms. Stop before any timed attempts on failure. Only the stock implementation previously timed is the systems comparator. This does not establish a fastest available optimizer.

[Engineering probes](ENGINEERING.md) using synthetic inputs motivated the change in inference batch size. Except for full and flat, run a single forward pass per requested chunk, keeping the panel in its original memory format. This includes fixed, fresh and history as well as packed. Warm all prefix and suffix lengths. Require identical correctness bits on synthetic inputs, and compare every observable real overlap with the original batching.

Fresh and history first read 3,584 images. Reject uniform counts at or below 265 or 57 on noisy or Tiny respectively. History subsequently puts the correct IDs from the previous observed check first, pads them to the task target with random other IDs, and uses the exact conditional test. The suffix is never used for rejection. All screens share an initial permutation stream from PCG64(seed + 600000). Fresh and history advance it once per check. Fixed uses the old mixture stream from seed + 700000. The [first-hit argument](THEORY.md) is for each policy separately. Do not infer a simultaneous 1% guarantee across arms or seeds.

Time exactly 432 attempts after both reviewers approve this commit. For i = 0,…,35 alternate tasks d = 0,1 starting with i modulo 2. Use seed 841000 + 1000d + i. Within a task and six-start block, PCG64(82100 + 100d + floor(i/6)) permutes the six arms in table order, then permutes the six shifts. Add shift number i modulo six to (0,1,5,2,4,3) modulo six, then index the permuted names. Every position and ordered within-start adjacency is balanced within each six-start block. No substitutions, tuning or expansion. Preserve incomplete runs and stop on any exception.

## Inference and integrity

Divide the sum of all wall times by hits. A saving is 100 × (1 − candidate cost / reference cost). Pair the 36 ascending starts within task and use 20,000 bootstrap draws shared across arms from PCG64(83100 + d). Use the 250th and 19,750th order statistics in increasing order for pointwise 97.5% intervals, with undefined draws counted as negative infinity. These intervals condition on this panel, environment and algorithm selection. Background drift, changes of hardware and generalization to mature accuracy remain unmeasured.

A pass requires at least 18 full hits, exactly matched outcomes, first stop and secondary counts for the pair, at least 5% observed savings and a positive lower endpoint. Undefined comparisons fail. Any conflicting overlap, inconsistent endpoint for a common stop, or differing stopping trajectory among any of the three full controls anywhere blocks both claims. A rejection at the first full pass fails fidelity for that screen even if the terminal audit at update 240 passes. Require reproducible replay twice and independent evidence reviews before release. Report first misses, all other observable rejected successes and unobservable cases. [Block omissions and observed rejections](../replicate/sensitivity.py) and the [one-step power calculation](power.py) are descriptive. Quantify them even if either gate fails.

## Reproduction

Use the [same environment](../readcost/README.md) from repository root. Keep the published datasets, model code and [manifest](freeze.json) fixed. The collector [run_plain.py](run_plain.py) is for one prospective cohort. Do not run it to reproduce existing results. Replay into a new directory.

```sh
export PYTHONPATH=plaincheck:readcost:syncstudy:late:trial:crossings
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -B -m unittest discover -s plaincheck -q
python -B plaincheck/replay_plain.py --out /tmp/plain-replay
cmp /tmp/plain-replay/analysis.json plaincheck/results/analysis.json
cmp /tmp/plain-replay/REPORT.md plaincheck/results/REPORT.md
python -B replicate/sensitivity.py plaincheck/results
python -B plaincheck/power.py
```

On a compatible MPS machine, `python -B plaincheck/parity.py` reproduces the synthetic numerical check. Report version or device differences. These synthetic updates carry no task performance evidence.
