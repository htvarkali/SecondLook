# Two tasks for measuring the cost of restart decisions

Both tasks predict an English letter from 26 classes. They use different measurements, with a fixed row partition for each task. Compared with Wine, they introduce more labels and more training examples. Empirical difficulty depends on the stopping target and the training setup.

| UCI source | Input representation | Training | Progress | Secondary |
|---|---|---:|---:|---:|
| [Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition) | 16 integer measurements of a distorted printed letter | 15,480 | 520 | 4,000 |
| [ISOLET](https://archive.ics.uci.edu/dataset/54/isolet) | 617 features extracted from a spoken letter name | 5,718 | 520 | 1,559 |

## Partition and preprocessing

For Letter, use the first 16,000 rows for development and the last 4,000 as the secondary panel, following UCI's usual split. For ISOLET, groups 1–4 supply the development rows and group 5 supplies the secondary panel. Read the original files in row order. Within each development pool, use scikit-learn's stratified `train_test_split` with random state 74531 and reserve 520 rows for progress monitoring. [The loader](data.py) checks a digest of the ordered row indices. Fit `StandardScaler` only on the remaining training examples. Map A–Z or 1–26 to 0–25. Return CPU float32 features and int64 class indices. Load the panels once before timing training.

The split separates rows. Letter's compressed features can coincide across rows. **47 of 520 progress and 370 of 4,000 secondary** examples have an identical input vector in training. These counts include repeated rows and ignore labels. Retain the published order and interpret secondary accuracy accordingly. For ISOLET, neither held-out panel has an exact feature match in training. The progress panel can share speakers with training. The secondary speaker group is separate. Repeated model starts on the same rows measure training variability conditional on those panels.

## Obtain the inputs

Download the [Letter archive](https://archive.ics.uci.edu/static/public/59/letter+recognition.zip) as `letter.zip` and the [ISOLET archive](https://archive.ics.uci.edu/static/public/54/isolet.zip) as `isolet.zip` into one local directory outside Git. The repository contains no copies. The study never downloads data. Each loader call checks the complete ZIP bytes against these SHA-256 values before opening either archive. ISOLET stores two Unix compress files inside the ZIP. The loader passes only these verified bytes to `/usr/bin/gzip -dc` on standard input and reads the result in memory.

| File | SHA-256 |
|---|---|
| letter.zip | `3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f` |
| isolet.zip | `fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053` |

Use the [pinned environment](../extensions/requirements.txt) and set `IMPACT_DATA` to that directory. Run the input checks from the project root.

```sh
PYTHONPATH=.:extensions:src python -B -m unittest impact.test_data -v
```

With `IMPACT_DATA` unset, three self-contained tests run and the two full dataset checks skip.

## Attribution

- Slate, D. (1991). [Letter Recognition](https://doi.org/10.24432/C5ZP40). UCI Machine Learning Repository.
- Cole, R. and Fanty, M. (1991). [ISOLET](https://doi.org/10.24432/C51G69). UCI Machine Learning Repository.

The UCI records above list both datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The row splits, label conversion and standardization described here are study-specific transformations.
