# Priority validation

[Design](PROTOCOL.md) · [Policy search](SEARCH.md) · [Frozen forecasts](development/freeze.json) · [Measured contrasts](summary.json) · [Price bound](PRICES.md) · [Fixed order](FIXED_ORDER.md) · [Schedule control](SCHEDULES.md) · [Study report](REPORT.md) · [CNN transfer](CACHE.md)

This study uses a fixed set of examples ranked by four other models. It asks whether those examples expose failing checkpoints sooner and whether that translates into lower time per verified hit. It is separate from the [earlier training studies](../EVIDENCE.md). The labels are known. The resource here is the cost of scoring a model on them.

## Order of evidence

1. [Design commit](https://github.com/htvarkali/SecondLook/commit/091d9b31014c47e3783c2d645e3ebb46ce585346) recorded the collector, protocol and optimizer before fitting.
2. [Freeze commit](https://github.com/htvarkali/SecondLook/commit/63c9b96de2e8e34a77904d05edf1f84c64f4c41a) recorded the development receipts, targets, analysis, prices and policy choices before evaluation. SHA-256 of the frozen file is `7d1d217b0298f9336ab1d93be9821625640e1d76f02b9fb1de164a3158fcf7ce`.
3. The [session](results/session.json) references that exact file. The [200 attempts](results/attempts.jsonl) include setup and clock readings, chunk lengths and packed error indicators. The [receipt](results/done.json) identifies the log. [Analysis](analyze.py) replays the boundaries and compares predictions on every overlapping example against the full runs.
4. The finite price comparisons and optimized subset replay were added after the freeze. They are exploratory. Only the five measured arms and the endpoints in the protocol determine the primary result.

All reviews recorded here were internal Codex checks. They are neither external peer review nor independent replication on another system.

## Audit existing data

Use Python 3.12 with NumPy, CPU PyTorch and Matplotlib as described in the [environment notes](../README.md). From the repository root, the following commands recompute the reports and compare them byte by byte.

~~~sh
set -e
cd synthesis/priority
python -B -m unittest discover
python -B analyze.py --audit-forecast | diff -u summary.json -
python -B price_limits.py | diff -u frontier.json -
python -B fixed_order.py | diff -u fixed_order.json -
python -B schedules.py | diff -u schedules.json -
python -B cache_transfer.py | diff -u cache_transfer.json -
python -B figure.py
~~~

Times are in nanoseconds in the raw logs, milliseconds in the analysis. Error indicators are bit-packed in big-endian order with zero denoting correct. Within a check the bits follow the actual input order for that arm. The full arm keeps the original panel order. The four auxiliary bit strings and the tie permutation determine the group. The start seed gives the uniform complement order. The forecast audit independently sums the exact integer hypergeometric tails of the finalists and rebuilds their scores from development data. It does not refit the search.

## Independent new collection

Do not overwrite the original receipts. Exact clock values are machine dependent. New runs require the two public training archives for each task. Get `train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz` from the [MNIST mirror](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) and the [Fashion-MNIST release](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) in separate directories. The [driver](study.py) checks all four file digests and never opens the official test data. The two entry points below illustrate the original order in a clean copy of the study source with no output directories.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B study.py develop --digits "$DIGITS" --fashion "$FASHION" --out development
~~~

Record the resulting forecasts and their printed digest before collecting new outcomes. Then use that new digest as `ANCHOR`.

~~~sh
python -B study.py measure --digits "$DIGITS" --fashion "$FASHION" --out results \
    --freeze development/freeze.json --anchor "$ANCHOR"
~~~

Both phases refuse to overwrite an existing directory. The second checks the environment and all frozen inputs. No new fit or measurement is needed to audit the archived evidence.
