# Dense Covertype evaluation

[Study design](PROTOCOL.md) · [Frozen policies](development/freeze.json) · [Measured comparisons](REPORT.md) · [Raw groups](results)

## Provenance

- The [design release](https://github.com/htvarkali/SecondLook/commit/0ff4ea261a298d401b914f1546bcbf3d82e81a7d) fixed the comparison before any training on this corpus.
- The [pilot release](https://github.com/htvarkali/SecondLook/commit/ad5dd99a179b992303e0485be2eecf337db3f895) fixed all twelve policies before evaluation.
- J. Blackard, [Covertype](https://doi.org/10.24432/C50K5N), UCI Machine Learning Repository, 1998. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered exact duplicates, split by shuffled row, normalized continuous features on training data and converted class labels to zero-based indices. No feature duplicates were removed in the pinned file.
- The experiment used a shared Apple M1 CPU, one PyTorch thread, FP32, Python 3.12, PyTorch 2.16 and NumPy 2.6. The study uses separate pilot and evaluation rows and seeds. The rows are spatially related.

## Replay without training or downloads

Run from the repository root. The first command checks pilot refitting, clocks, ordered error streams, decisions and bootstrap results. The report uses the checked summaries. It includes all 12 comparisons and the original first-hit analysis. The separate game calculation is a mathematical illustration after the experiment. It reads only the pilot target.

```sh
python -B synthesis/dense/study_dense.py replay --test
python -B synthesis/dense/report_dense.py --check
python -B synthesis/dense/repair_gap.py
python -B synthesis/dense/exposure.py
python -B -m unittest discover -s synthesis/dense
```

Each of 24 gzip records holds twelve matched trials, paid ranking vectors where used, the reference prediction errors, observed deviations and hashes, and timing components. The auditor replays stored outputs. It cannot attest the physical clock or reconstruct unrecorded logits. Shared-host variation remains a limitation.

## Recollecting clocks

Use an isolated copy of the source tree. Keep the original development files. Exclude only the archived `synthesis/dense/results` folder from that copy. The collector refuses existing output directories. Download the [archive](https://archive.ics.uci.edu/static/public/31/covertype.zip) to the temporary directory. The loader verifies the SHA-256 checksum before reading any rows.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B synthesis/dense/study_dense.py evaluate --data /tmp/covertype.zip \
  --anchor 437d860db1069861099d7276ecd52082e574a220a42329708c702b7ee32c3ff5
python -B synthesis/dense/study_dense.py replay --test
python -B synthesis/dense/report_dense.py
```

For an independent pilot, start with another isolated copy excluding both development and results. Run `python -B synthesis/dense/study_dense.py develop --data /tmp/covertype.zip`, then `python -B synthesis/dense/study_dense.py replay`. New development clocks can change the selected rules. Use the new freeze hash for any new experiment. Keep these records separate from the published trial.

### Interpreting Quota

The [two-price search theorem](../scale/REPAIR.md) concerns an adversarial placement on a single failing panel. The [sampler](quota.py) draws the individual-query quota from exact integer cumulative weights. The deployed version reads chunks and carries witnesses between checks. The failure count, turnover cap and per-item prices assumed by the theorem need not describe those checks. Only current observed errors can certify a rejection. The proof does not predict that Quota will run faster than Old.

### Post-study matched replay

[Exposure analysis](exposure.py) fixes the incoming witness list of each arm at each recorded post-anchor check. It uses the corresponding complete model errors, verifies the actual purchases, then compares the chunk identities and order under both rules using the same within-group shuffles. It reports 22 such checks for each history, with the same 22 underlying checkpoints. These are paired local counterfactuals. They cannot be counted as 44 independent observations.

On a failure, if the number of outside errors prefetched before the old group is smaller than the number of corrected old items, both rules must read all old items and reach the same rounded outside rank. Passes require every chunk. In the data, all nine failures met this sufficient condition and all 13 other checks passed. Neither history gave a change in purchased chunks. The real training clocks can still differ.
