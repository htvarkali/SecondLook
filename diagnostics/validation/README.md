# Can a larger public archive test the restart decision?

**Only the training-curve component is observable here.** The DeepOBS baseline archive supplies three additional image-classification settings with nine candidate replication seeds each. These records can test the mechanics of replaying a fixed training-metric rule. They cannot establish the gain from buying a derivative probe, a validation-target speedup, or hardware savings. This is a structural audit. It selects no target and estimates no policy outcomes.

## What we verified

We chose the three CIFAR and SVHN classification problems with repeated Adam settings in [DeepOBS_Baselines, revision 3da285a](https://github.com/fsschneider/DeepOBS_Baselines/tree/3da285abf9786e823aaef6d0fc0c9c98ef5d6d83). This adds three larger architectures while keeping one optimizer and a small download. [Schneider, Balles & Hennig, §4](https://arxiv.org/pdf/1903.05499#page=7) describe the 36-rate search and repetitions. [The appendix, P4, P6 and P7](https://arxiv.org/pdf/1903.05499#page=14) specifies these networks and schedules. The authors' [MIT license](https://github.com/fsschneider/DeepOBS_Baselines/blob/3da285abf9786e823aaef6d0fc0c9c98ef5d6d83/LICENSE) accompanies the source. Only metadata and checksums are distributed here.

| Task and model | Epochs | Batch | Adam rate for seeds 43–51 | Logs | Epoch loss/accuracy pairs | Minibatch losses |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10, 3C3D | 100 | 128 | 3.9810717055e-4 | 10 | 1,010 | 390,000 |
| CIFAR-100, All-CNN-C | 350 | 256 | 1e-3 | 10 | 3,510 | 682,500 |
| SVHN, WRN-16-4 | 160 | 128 | 1.5848931925e-4 | 10 | 1,610 | 800,000 |
| All files audited | | | | 30 | 6,130 | 1,872,500 |

**Seed 42 is quarantined.** The [pinned file list](https://api.github.com/repos/fsschneider/DeepOBS_Baselines/git/trees/3da285abf9786e823aaef6d0fc0c9c98ef5d6d83?recursive=1) has one seed 42 log in each of 36 Adam directories per task. Exactly one directory per task also has seeds 43–51. Seed 42 thus overlaps the tuning grid. Its stored learning rate also differs at low precision for CIFAR-10 and SVHN. The table audits all logs, including 42. Subsequent exploratory use should exclude it uniformly. The nine remaining logs per task match exactly on reported settings. The archive does not establish independence of every random stream, completeness of unpublished runs, or absence of upstream selection effects.

The [v1.1.0 runner](https://github.com/fsschneider/DeepOBS/blob/0e2da4414144956e1b64e9ea0832084154cf820e/deepobs/tensorflow/runners/standard_runner.py#L435-L534) evaluates before the first update and after each epoch. Each epoch entry pairs a training loss with a training accuracy. The training evaluation takes batches from a shuffled training pipeline in [CIFAR-10](https://github.com/fsschneider/DeepOBS/blob/v1.1.0/deepobs/tensorflow/datasets/cifar10.py#L129-L147), [CIFAR-100](https://github.com/fsschneider/DeepOBS/blob/v1.1.0/deepobs/tensorflow/datasets/cifar100.py#L131-L148) and [SVHN](https://github.com/fsschneider/DeepOBS/blob/v1.1.0/deepobs/tensorflow/datasets/svhn.py#L128-L146). This is a noisy in-sample monitor. Minibatch counts reflect the archived lengths and log interval one. The epoch-level series have no finer timestamps. The JSON contains test arrays, which the parser decodes as part of the file and the audit ignores entirely.

## Reproduce from the repository root

Use Python 3.10+ and curl. The first explicit fetch downloads only missing JSON logs into the ignored local cache. No upstream code or model checkpoint is loaded.

```sh
python -m unittest diagnostics.validation.test_audit
python -m diagnostics.validation.audit --fetch
python -m diagnostics.validation.audit
```

To recheck grid membership independently of the selected files, download the upstream metadata after creating the cache above.

```sh
curl -q -fsS --max-filesize 2000000 --max-time 45 \
  'https://api.github.com/repos/fsschneider/DeepOBS_Baselines/git/trees/3da285abf9786e823aaef6d0fc0c9c98ef5d6d83?recursive=1' \
  -o diagnostics/validation/.study/tree.json
python -m diagnostics.validation.audit --index diagnostics/validation/.study/tree.json
```

[archive.csv](archive.csv) pins 38,206,933 bytes. We matched the initial downloads to the upstream Git blob identifiers and recorded SHA-256 digests. [audit.py](audit.py) reconstructs each URL from its task, seed and timestamp. It checks sizes and digests before parsing, checks the recorded optimizer and configuration, and rejects missing seeds, malformed or incomplete training series, nonfinite entries, out-of-range accuracies and identical paired epoch curves within a task. The audit stops on failure. It never drops individual bad runs or interpolates a missing observation. The optional index check also verifies the revision, grid, paths and file sizes. A complete implicit array cannot rule out an upstream logging error.

## What independent transfer would require

1. **Freeze the transfer claim first.** Specify a training-only replay as a separate exploratory question. For a stronger transfer test, lock the source-trained policy, feature and time scaling, task selection, targets and decision times before evaluating new seeds. Label any target-task refit separately. Use independent pilot data for calibration. Keep official test metrics out of model and threshold selection.
2. **Collect paired measurements.** Log frequent observations from a disjoint progress split, cheap features, the specified derivative and matched first-order probes, and synchronized marginal time for each. Record identical starts and data order, preserve failed and censored attempts, and check that observing a probe leaves the underlying training path unchanged. This archive supplies none of those paired probe observations.
3. **Preserve productive waiting.** Compare a frozen purchase rule against waiting for an equal-cost training block, cheap-only, fixed cutoff, always-buy and rate-matched controls. Count intervening first hits before later decisions. Charge setup, monitoring, prediction, acquisition and abandoned work. Use a replay resolution justified by observation times.
4. **Obtain enough independent starts.** Base sample sizes on the smallest relevant work-per-solve change, anticipated hit and live-decision counts, and multiplicity across settings. Estimate uncertainty by paired starts within task, retain zero-solve cells and report harms. Thousands of correlated observations from nine runs cannot substitute for independent starts. Evidence from these three selected Adam settings alone cannot support cross-optimizer or broad task transfer.

We also checked [Pythia's multiple-seed release](https://github.com/EleutherAI/pythia#multiple-random-seeds). It points to external run logs. The [repository evaluation directory](https://github.com/EleutherAI/pythia/tree/main/evals/pythia-v1) had no matching extra-seed directories in this audit. We did not verify the external logging service or infer that no suitable logs exist.
