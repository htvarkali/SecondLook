# Monitoring after a late start

The [protocol](PROTOCOL.md) specifies one test of a single fitted prefix against two identical late controls and a half-frequency challenger. [Planning estimates](BASELINE.md) use older paths only. See [data provenance](DATA.md) and the [locked development decisions](calibration/policy.json).

The 12 development paths jointly determine the evaluation configuration. If either fit fails the evaluation stops. The synthetic noise stays float32 through clipping and normalization, without rounding to integers. The synthetic warm-up includes permutation, gather, a full check and a split check with a forced remainder. Both fitted prefixes and the warm-up prefix are multiples of 512. The last inference batch has 368 images for a complete check in each case. The old ratio of validation images to training images per check interval was 12.5. Here it is 9.375 before any screening. This is still an expensive monitoring workload.

## Offline replay

Use the versions in [the development session](calibration/session.json) for strict reproduction. The replay uses NumPy, SciPy, Pillow and PyTorch. It needs neither MPS nor image archives. From the repository root after release, choose a new output directory.

```sh
export PYTHONPATH=late:trial:crossings
python -B -m unittest discover -s late
python -B late/audit.py --out replay
cmp replay/REPORT.md late/results/REPORT.md
cmp replay/analysis.json late/results/analysis.json
```

## Independent hardware replication

On an MPS host, put both original archives in a local directory called data. Never commit images. The second command below uses the committed calibration for exact policy replication, regardless of the local development output. Different hardware or library versions can change the paths, elapsed times and split digests. The strict replay checks versions and splits against the published calibration. Use fresh output directories for every independent replication.

```sh
export PYTHONPATH=late:trial:crossings PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B late/live.py develop --cifar data --tiny data --out local-development
python -B late/live.py test --cifar data --tiny data --out local-test
python -B late/audit.py --input local-test --out local-report
```

The restricted timing window pays for the screen permutation and all training and validation decisions. Each arm gets the same fitted target and first step. The canonical end-of-run audit, shared setup, writing, and the incremental fit cost are outside the per-attempt timer. Evaluation runs with no hit are charged in full. The question is whether validation purchases fewer predictions without changing the first detected hit on the late grid.
