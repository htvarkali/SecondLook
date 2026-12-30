# Reducing validation waits on one GPU

[Predeclared comparison](PROTOCOL.md) · [Earlier evidence](../late/FINDINGS.md) · [Input archives](../late/DATA.md)

The original late control calls the previous implementation directly. The fast control and timing twin use one Metal invocation per scoring stage to compare each row with its true-class score, break ties at the smallest index, and flag invalid scores or labels. They and all other optimized arms avoid explicit waits between updates. The screen only buys a second intermediate result in a fixed count range. All positive decisions still require all 6,000 predictions.

The [synthetic scoring benchmark](bench.py) and [measurements](baseline.txt) are for logits already on the GPU. Values are median then mean milliseconds over 32 timed repetitions per shape. They exclude the CNN. The full training trial is the relevant test of deployment speed.

## Development

The [search](development.py) uses the six earlier paths per task and a nominal decision price of 250 images. For each pair of batch boundaries and first cutoff, consider the largest feasible second cutoff from floating-point hypergeometric probabilities. Maximize expected images saved on development failures minus price times expected intermediate decisions on all retained checks. Then choose a bypass threshold holding the cutoffs fixed, using the same objective. This is a constrained search heuristic. It does not establish globally optimal boundaries. The separate exact calculation checks the actual risk at the target. The gated event is the union of a low first count and the intersection of two lower-count events. It decreases as wrong bits turn correct, so the target risk is worst among passing counts.

| Task | Worst rejection probability | Expected intermediate decisions on development paths | Expected images saved on failures |
|---|---:|---:|---:|
| noisy100 | 0.9546% | 24.98 | 22,166 |
| tiny200 | 0.9604% | 47.64 | 49,019 |

For the legacy comparison only the reference time, control count and relative savings change. The requirement for agreement with both optimized controls and legacy, the 5% margin, the positive lower endpoint, 18 reference hits, 10% twin check and full integrity still apply.

## Reproduction

Use the versions in [the prior environment](../late/calibration/session.json). From the repository root run the following. The development check does not train any models. The replay needs no image archives. Metal tests skip without MPS.

```sh
export PYTHONPATH=syncstudy:late:trial:crossings
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -B -m unittest discover -s syncstudy
python -B syncstudy/development.py
python -B syncstudy/replay.py --out replay-sync
cmp replay-sync/REPORT.md syncstudy/results/REPORT.md
cmp replay-sync/analysis.json syncstudy/results/analysis.json
```

Independent replications on Apple MPS need both [archives](../late/DATA.md) under data, a new output directory and the frozen environment. GPU timings are device and load dependent. Preserve any partial attempt log on interruption. Never replace the original observations.

```sh
python -B syncstudy/bench.py
python -B syncstudy/run_sync.py --cifar data --tiny data --out independent-run
python -B syncstudy/replay.py --input independent-run --out independent-report
```
