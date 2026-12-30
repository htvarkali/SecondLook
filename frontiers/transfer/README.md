# Does the decision procedure carry over to tabular classification?

**Wine is an easy-domain check.** On 24 disposable calibration starts, all runs reached the monitored target by update 35. Some reached it before a paid decision was possible. The limited variation in failure by update 80 is a reason to retain this task and report any degenerate rules. These calibration curves provide no evidence for policy savings.

The [study driver](../study.py) distinguishes two questions. **Refitting** tests whether the procedure carries over by fitting and tuning fresh decision rules separately on each Wine optimizer's development starts. **Zero-shot policy transfer** applies a rule trained on the corresponding Digits or Fashion-MNIST residual MLP optimizer directly to Wine features. Only the policy is zero-shot. All routes share the Wine task target calibrated here. Feature scales may differ substantially across domains.

## Data and split

[Wine at UCI](https://doi.org/10.24432/C5PC7J), credited to Stefan Aeberhard and M. Forina under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), describes three cultivars with 13 chemical measurements. We use the copy bundled in [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html). No download or raw redistribution is needed. The code checks the byte digests of all input features and labels and the ordered partition indices.

Partition the 178 examples once by stratified sampling without replacement. Hold out 72 with random state 38821. Divide those rows equally by stratified sampling with random state 38822. Fit a StandardScaler on training rows alone, then transform each panel and cast inputs to float32.

| Panel | Class counts in label order | Use |
|---|---|---|
| Training, 106 | 35, 42, 29 | Updates, fitting the scaler and derivative batches |
| Progress, 36 | 12, 14, 10 | Repeated accuracy checks and progress loss features |
| Secondary, 36 | 12, 15, 9 | Accuracy at the first hit on eligible evaluation attempts only |

Attempt splits separate random starts. They reuse those fixed panels. For a policy that keeps a successful attempt through its first hit, secondary accuracy is the fraction correct on the 36 secondary rows at that state. Average only over that policy's retained hits and show the denominator. This is a selection-dependent description on a small, reused panel. A censored or abandoned start has no secondary score. Calibration and development never score this panel.

## Frozen design

A fully connected GELU classifier has widths 13, 64, 32 and 3, with biases and 3,075 parameters. Use independent minibatches of 64 drawn with replacement. Momentum SGD uses learning rate 0.08 and momentum 0.9. AdamW uses 0.003 and decay 0.01. All records run on CPU. For an optional shift split, halve the initial weights and biases before the first update.

Following the [image protocol](../../extensions/PROTOCOL.md), check the first accuracy at or above the target at updates 0, 5, …, 80. Hits at 10 precede probing. Hits at 15 precede a delayed decision. Live starts at 10 supply the same 24 cheap features, four central-difference features and four matched first-order features as the image runner. The gradient probe uses the first 64 training rows. The control uses the next four 64-row blocks modulo 106, so their examples overlap each other and the original probe. They match the number of backward passes only. The [policy replay](../../diagnostics/policies/README.md) charges a purchase four update equivalents. The record's elapsed CPU time includes collecting both probes on every live start and excludes secondary scoring. It cannot measure a deployed policy's latency.

The seed is 590,000,000 plus 100,000 times the zero-based split position, plus 10,000 times the cell position, plus the attempt index. The [implementation](experiment.py) fixes both orders. Indices start at zero, with a limit of 12 on pilot and 10,000 on each other split. Batch sampling and Gaussian probing use separate offsets of one and two billion. Each start reinitializes model, optimizer and update stream.

## Pilot and reproduction

Each row of [pilot.json](pilot.json) gives progress counts out of 36 in monitor order, one full trajectory per pilot index. The unreachable calibration target of 2 forces observation through update 80. The [locked target](targets.json) is the third-smallest peak of 12 independently initialized attempts per cell, the lower empirical 25th percentile. No pilot start belongs in policy development or evaluation.

| Setting | Target | Live after 10 | Live after 15 | Last first hit | Hits by 80 |
|---|---:|---:|---:|---:|---:|
| wine_mlp_sgd | 35/36 | 10/12 | 5/12 | 25 | 12/12 |
| wine_mlp_adamw | 35/36 | 9/12 | 6/12 | 35 | 12/12 |

With [the image dependencies](../../extensions/requirements.txt) installed, run from the repository root.

```sh
PYTHONPATH=extensions:src python -B -m unittest frontiers.transfer.test_experiment
PYTHONPATH=extensions:src python -B -m frontiers.transfer.experiment
```

The second command rechecks all calibration histories and targets without overwriting either file. The [tests](test_experiment.py) include a separate analytic softmax-gradient calculation, probe-free replay, exact agreement with the image runner after model substitution, first-hit precedence and synthetic secondary scoring.

The public API is `from frontiers.transfer.experiment import CELLS, attempt, seed_of`. Set `torch.set_num_threads(1)` in the driver. Each `attempt(cell, split, index)` returns one compatible Record with the split and index included. Use disjoint fit, tune and test starts under the reviewed workflow. Comparisons are paired within setting. The module does not launch a study.
