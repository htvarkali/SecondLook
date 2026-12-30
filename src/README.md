# Exploratory studies

For the main experiment, installation and paper build, see the [project README](../README.md). The pilots below informed its design. Run these optional commands from the repository root with the [Python dependencies](../requirements.txt) installed. The screens and trajectory generator use NumPy. The prediction and restart analyses also use scikit-learn.

## XOR prediction

The generator writes 12 compressed arrays into its working directory. The analysis scripts read those arrays there and print their results. This sequence keeps the generated files in a separate, ignored directory.

```sh
mkdir -p .study/xor-pilot
(
  cd .study/xor-pilot || exit 1
  python3 ../../src/pilot.py &&
  python3 ../../src/analyze.py &&
  python3 ../../src/skeptic.py &&
  python3 ../../src/confirm.py ../../data/codex_xor_200_seeds.csv
)
```

- `pilot.py` checks derivatives and trains 1,000 starts at each radius and learning rate. The [12,000-row archive](../data/claude_xor_12000_runs.csv) contains selected summaries. The scripts need the denser arrays generated above.
- `analyze.py` evaluates six settings by cross-validation. `skeptic.py` compares against outputs, weights and longer histories at radii 2 and 4.
- `confirm.py` needs only `r_R1_lr1.npz` and the [200-start archive](../data/codex_xor_200_seeds.csv). It excludes a shared start from fitting. These same 200 starts later informed restart design. See the [historical results](../notes/pilot-results.md).

## Setting screens and restart pilot

These commands run independently of the preceding arrays and overwrite their corresponding CSVs in `results/`.

```sh
python3 src/failure_rates.py
python3 src/settings_screen.py
python3 src/restart_value.py
```

- `failure_rates.py` checks derivatives and screens four wider networks with batch seed 1001 and radius 1. It saves [counts](../results/task1_failure_rates.csv) and [per-start losses](../results/task1_runs.csv). Pass `--output-dir PATH` to redirect both. The archive used Python 3.12.4 and NumPy 2.2.6.
- `settings_screen.py` [screens five networks](../results/settings_screen.csv) at radii 2, 4 and 8 with batch seed 2002. Both screens reuse random streams across settings and define failure by final loss at 20,000 updates.
- `restart_value.py` regenerates the radius-1 training batch in memory, reads the 200-start archive and recomputes first hits. Its [cost estimates](../results/restart_value.csv) average 300 overlapping splits of those starts. Each Hessian is charged 18 gradient evaluations.

The separate [XOR perturbation pilot](../notes/curvature/README.md) has its own replay instructions.
