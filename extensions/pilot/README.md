# Engineering checks only

The 96 CPU records in calibration.jsonl are 12 disposable starts per cell. A sentinel target of 2 keeps training alive for all 80 updates. Use the maximum of the 17 recorded accuracies to obtain the third order statistic, saved in targets.json. The lowest calibration target, 36.56% for convolutional SGD on Digits, reflects slow learning over this short horizon. It is not a performance claim.

The 24 Apple M1 GPU attempts in integration.csv exercise Fixed, TimeCheap and TimeRich on one separate shared smoke seed in each cell. This tests synchronization, basic deployment and policy input shapes. The calibration records also supply the tiny provisional fit and tuning samples (seven and five starts, 32 trees) and the in-sample mixture replay in the last two columns. This deliberate data reuse and the cold, unbalanced device order disqualify every pilot number from performance claims. Do not pool these starts with the new study.

The pilot was repeated on the same seeds after adding secant, optimizer-state and gradient-dispersion controls. All eight target values remained identical. For replication use a separate checkout. With the extension dependencies installed and the data cache prepared, run these from the repository root.

```sh
python extensions/training.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python extensions/pilot_check.py
```

The second command requires an available Apple GPU. Measured seconds vary. Never replace the frozen calibration targets with new values for an ongoing experiment.
