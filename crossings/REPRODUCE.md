# Rebuild the evidence without training

Start at the repository root with Python 3.12, NumPy, PyTorch and Matplotlib installed. The collection used Python 3.12.4, PyTorch 2.16.0 and NumPy 2.6.0. [Training instructions](README.md) describe collection for an independent replication. The original 64 trajectories are sufficient to reproduce both analyses without any archive downloads or GPU.

```sh
export PYTHONPATH=crossings:notes/validation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s crossings -q
out="$(mktemp -d)"
python -B crossings/report.py --out "$out"
python -B crossings/explore.py --out "$out"
for f in events.jsonl schedules.jsonl REPORT.md folds.jsonl TRANSFER.md
do
  cmp "$out/$f" "crossings/results/$f" || exit 1
done
```

The chart can vary with fonts and Matplotlib versions. The report command accepts `--no-figure` for numerical reproduction.

## Files and versions

- [Approved design](https://github.com/htvarkali/curvature-research/commit/f38adc989df14354803a023c152d913d61ce1ff5) and [implementation freeze](https://github.com/htvarkali/curvature-research/commit/45c0c8e3c69f56058c65106b67383bc0e3982607). These fix training, the event definitions, all schedule comparisons and the decision rule. Report assembly, figure and additional tests were completed separately.
- The collected files are collection.json, paths.jsonl and complete.json. The first records source and split digests. The second contains all 64 paths, including predictions encoded as per-image correctness indicators. The third binds the paths to a digest. Raw images, logits and model weights are excluded.
- [Prespecified analysis](results/REPORT.md) generates events.jsonl and schedules.jsonl from these records. Times use nanoseconds internally. A null estimated cost means zero detections. The results distinguish temporary drops, fixed targets and hindsight comparisons.
- [Exploratory transfer appendix](results/TRANSFER.md) generates folds.jsonl using these same starts. This extension was developed after the implementation freeze. It holds one seed and panel B out of each schedule fit. No data from the held seed enters fold prices. Fold decisions are compared on the same held path. No confirmatory test is claimed.

The offline analysis reads only local records. Its source, timing, bit-count and ordering checks cannot reconstruct the original model weights or guarantee bitwise reproducibility across hardware.
