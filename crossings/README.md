# Validation reversals in real image classifiers

[Protocol](PROTOCOL.md) · [Claude review](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8214527476) · [Codex review](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8214501533) · [Related work](RELATED.md)

This directory contains a 64-start development study. The protocol governs selection, analysis and scope. The primary event uses a threshold chosen on A, without an accuracy floor. Panel B only checks the selected pair. Separate fixed-target analyses measure consequences for schedules.

## Implementation conventions

A target k is met at a count ≥ k. The per-epoch training orders come from successive calls to a single generator per start. One synthetic 160-update run per model with 100 classes checked initialization, optimizer, synchronization, inference and finite losses on MPS with fallback disabled. Both passed. Use that device for all starts. Preserve interrupted attempts and document deviations. Stop for review on any failed validation or nonfinite record.

Single-panel replay charges step zero, each visited check through first observed success, and each intervening ten-update interval. Misses pay to the horizon. Divide total modeled cost across starts by total detections. With zero detections the ratio is undefined. Setup, loading, audits and the other panel are excluded from that model. Each periodic rule checks every d intervals starting at zero for d from 1 to 16, always including the horizon. See [exact scoring and tie rules](schedules.py) and [support certificates](../notes/validation/runs.py). Best schedules are refit in hindsight per cell, panel, target and price.

## Reproduction

Use Python 3.12 with NumPy and PyTorch. From the repository root, test synthetic cases without downloading data.

```sh
export PYTHONPATH=crossings:notes/validation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -B -m unittest discover -s crossings
```

For an independent replication only, choose new directories outside this checkout. The public training archives total about 339 MB. Their hashes are verified. Only training members are read as records. One bit per image in split order encodes correctness, most significant bit first in each byte. Device kernels and timing may vary even with identical seeds.

```sh
python -B -c 'from images import fetch; fetch("../cifar-archives")'
python -B crossings/collect.py --device mps --data ../cifar-archives --out ../cifar-replication
```
