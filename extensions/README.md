# Image-classifier restart study

[Plan](PLAN.md) · [Protocol](PROTOCOL.md) · [Prior work](NOVELTY.md) · [Decisions](DECISIONS.md) · [Fallback](SAFEGUARD.md) · [Review log](https://github.com/htvarkali/curvature-research/issues/18)

## Reproduce a published batch

This is a separate study. The previous manuscript and its results stay frozen. A run intended to support a new claim must first pass the [review gates](WORKFLOW.md). Reproduction commands use an independent output directory. From the repository root, with Python 3.12 and a C99 compiler for the original tests, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r extensions/requirements.txt
export PYTHONPATH=extensions:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0
python extensions/datasets_local.py fetch
python -m unittest discover -s extensions -q
python -m unittest discover -s tests -q
python extensions/study.py development --out .study/reproduction
python extensions/study.py verify --out .study/reproduction
```

The GPU phase requires a working Apple Metal device with no unsupported operations falling back to CPU. For a previously released evaluation, continue with

```sh
python extensions/study.py evaluation --out .study/reproduction
python extensions/study.py replay --out .study/reproduction
python extensions/study.py timing --out .study/reproduction
python extensions/study.py report --out .study/reproduction
python extensions/verify_tables.py .study/reproduction
```

Use the recorded wave ID for every command via --wave if replicating a later study. The reference machine has an Apple M1 with 8 GB of unified memory. Seeds isolate model initialization, sampler, probe, bootstrap and deployment. Timing values, available operations and floating-point trajectories can change across systems. Exact input, tree and environment checks deliberately stop a mismatched replay. Use the original CSV records for an independent arithmetic audit on another computer.

## Evidence layout

| Artifact | Purpose |
|---|---|
| [Pilot](pilot/README.md) | Calibrate separate validation targets for eight settings and exercise deployment |
| development.jsonl, lock.json | Fit and tuning attempts, chosen thresholds, tree digests, input fingerprints and cutoff-boundary counts |
| evaluation.jsonl, decisions.csv | Per-attempt first hits and stop actions with primary and shifted cohorts kept apart |
| summary.csv, contrasts.csv | Work, solves, discarded successes, secondary-panel accuracy, fixed-budget probability, fitting sensitivity and conditional paired intervals |
| fallback.csv | Analytic mixture, simulation and the situations where the guarantee applies |
| gpu.csv, gpu_summary.csv, gpu_contrasts.csv | Real deployed attempts, including warmup exclusions, order, prefix agreement, fees reflected in elapsed time and descriptive block resampling |
| REPORT.md | Evidence tables generated from completed runs |

A blank cost means no successes. A blank interval can also mean an undefined resample. Inspect the counts. Never replace such entries with zero. All logging uses local datasets and public derived records without private accounts or raw images.
