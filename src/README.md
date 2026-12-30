- `pilot.py`: XOR 2-2-1 runs. Writes `.npz` files to the current folder.
- `analyze.py`, `skeptic.py`: pilot analysis. Need the `.npz` files from `pilot.py`.
- `confirm.py`: trains on Claude's runs, scores Codex's CSV. Needs `r_R1_lr1.npz`.
- `gen.py` implements the sigmoid networks, derivatives and optimizer. Its original `rates` command also sweeps other initialization ranges and runs the reference network. The advertised `full` command is unimplemented.
- `failure_rates.py` runs just the four Task 1 networks with the draft settings. It checks the analytic derivatives before training each network.

## Reproduce Task 1

Run from the repository root with NumPy installed. The archived run used Python 3.12.4 and NumPy 2.2.6.

```sh
python3 src/failure_rates.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Pass `--output-dir PATH` to the first command to save a separate copy.
The [summary](../results/task1_failure_rates.csv) reports counts, fractions and maximum absolute finite difference errors.
The [run table](../results/task1_runs.csv) records the two losses and flags for each initialization.

For each network, the supplied generator restarts NumPy's default random generator with batch seed 1001. It draws 200 rows of weights and biases uniformly from [−1, 1]. The zero-based row index identifies a start within the batch. The four setups share parts of the same random stream, so interpret the rates separately and reserve seed 1001 for this pilot.

Full-batch gradient descent uses learning rate 1 and the complete truth table. Failure means a mean squared error of at least 0.01 after 20,000 updates. An improving failure also has a loss at step 20,000 strictly below 99% of its loss at step 18,000.

All four failure rates fall below the draft's 10% threshold for revisiting settings in Task 2. None of the three failed runs met the improvement criterion. This pilot measures the frequency of failure only. It does not test predictive performance.
