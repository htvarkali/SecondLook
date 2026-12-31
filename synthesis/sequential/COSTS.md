# Charging feature preparation once per 600 episodes

[Plan](CAMPAIGN.md) · [Measurements](campaign/) · [Code](campaign7.py) · [Analysis](campaign_report.py). Regenerate with `python campaign_report.py --write`. There are 7,200 paired fits and 2,400 additional fits in the separate direct checks. The latter repeat two arms on the same episodes. Only the 1,200 paired starts enter inference. Loads, queries and possible outcomes are shared within a corpus.

## CIFAR-100

All 1,347,680 in-memory count checks including initial states matched the cached audit according to the receipts. The exact methods agree on every outcome. LateBlock changed 253 of 600 decisions. The shared preparation charge was 17.743 s per method. Each episode's clock includes schedule generation, all training, planning and cleanup through return to Python.

| Method | Hits | Episodes s | Charged s | ms per success |
|---|---:|---:|---:|---:|
| Block | 600 | 10.177 | 27.921 | 46.534 |
| Winner | 600 | 10.355 | 28.099 | 46.831 |
| Envelope | 600 | 10.657 | 28.400 | 47.334 |
| Rank | 600 | 9.873 | 27.616 | 46.027 |
| Segment | 600 | 8.006 | 25.749 | 42.915 |
| LateBlock | 600 | 6.775 | 24.518 | 40.864 |

Savings relative to each control. Positive favors Segment. Paired 99.4% percentile intervals condition on the observed common extraction charge. The decision requires at least 540 hits, a positive lower bound and at least 3% savings.

| Control | Saved % | Lower % | Upper % | Pass |
|---|---:|---:|---:|---|
| Block | 7.778 | 6.204 | 10.171 | True |
| Winner | 8.363 | 7.393 | 9.439 | True |
| Envelope | 9.335 | 8.170 | 11.006 | True |
| Rank | 6.762 | 5.533 | 8.479 | True |

**Direct archive-to-answer check**

| Method | New preparation s | Episodes s | Uninterrupted wall s |
|---|---:|---:|---:|
| Segment | 14.508 | 7.821 | 22.329 |
| Rank | 16.976 | 9.345 | 26.321 |

Segment saved 15.166% compared with Rank by this separate clock. One trial per method includes a fresh extraction from local files. The fingerprints and non-timing receipts match the paired runs. No interval is attached to a single wall clock.

## Tiny ImageNet

All 2,410,046 in-memory count checks including initial states matched the cached audit according to the receipts. The exact methods agree on every outcome. LateBlock changed 182 of 600 decisions. The shared preparation charge was 34.937 s per method. Each episode's clock includes schedule generation, all training, planning and cleanup through return to Python.

| Method | Hits | Episodes s | Charged s | ms per success |
|---|---:|---:|---:|---:|
| Block | 600 | 30.950 | 65.887 | 109.811 |
| Winner | 600 | 32.419 | 67.356 | 112.259 |
| Envelope | 600 | 32.707 | 67.644 | 112.739 |
| Rank | 600 | 27.500 | 62.437 | 104.062 |
| Segment | 600 | 22.581 | 57.518 | 95.863 |
| LateBlock | 600 | 15.924 | 50.861 | 84.768 |

Savings relative to each control. Positive favors Segment. Paired 99.4% percentile intervals condition on the observed common extraction charge. The decision requires at least 540 hits, a positive lower bound and at least 3% savings.

| Control | Saved % | Lower % | Upper % | Pass |
|---|---:|---:|---:|---|
| Block | 12.703 | 11.504 | 13.569 | True |
| Winner | 14.606 | 13.135 | 16.075 | True |
| Envelope | 14.970 | 13.688 | 16.067 | True |
| Rank | 7.879 | 6.645 | 8.970 | True |

**Direct archive-to-answer check**

| Method | New preparation s | Episodes s | Uninterrupted wall s |
|---|---:|---:|---:|
| Segment | 35.360 | 21.293 | 56.653 |
| Rank | 29.255 | 26.087 | 55.342 |

Segment took 2.368% longer compared with Rank by this separate clock. One trial per method includes a fresh extraction from local files. The fingerprints and non-timing receipts match the paired runs. No interval is attached to a single wall clock.

A corpus passes only when all four planned comparisons pass. The balanced mix and reuse horizon were constructed after earlier experiments. This check uses new records relative to those trials within familiar datasets. It does not test an unknown deployment mix, transfer to a second machine or training through an encoder.
