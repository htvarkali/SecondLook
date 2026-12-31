# Search and sequential validation

[Paper](../MANUSCRIPT.pdf) · [Source](../MANUSCRIPT.md) · [Prior work](PRIOR.md)

## What changed

A class-prototype update changes one score column. Across a consecutive run of updates to class j, a current error can disappear only if j is the truth or its sole better rival. Segment uses this observation to batch score calculations at run endpoints. At the first unresolved run it rolls back speculative updates to the start of that run and processes each remaining step with Block.

Segment cleared all four exact controls in eight repeated-update settings. Its head-only savings against the fastest of them ranged from 19.54% to 31.50%. It cleared none of the four shuffled settings and none of four file-order settings. Charging both recorded extraction jobs per attempt reduced every saving in the second study to below 0.08%. Sharing a newly measured extraction across 600 episodes in a later study preserved savings of 6.76% and 7.88% over the fastest measured exact alternative, conditional on a fixed mix and host. The results support a limited use case with previously cached representations and a requirement to recover the exact first crossing.

| Study | Protocol and immutable release | Evidence | Attempts |
|---|---|---|---:|
| Can expiry forecasts transfer? | [Design](PROTOCOL.md) · [published before pilot](https://github.com/htvarkali/SecondLook/commit/4bf7a52b166a28c3b5e3265e9f0d612d470a5406) · [frozen pilot](https://github.com/htvarkali/SecondLook/commit/e15985b3a7c7927d9e5ddb92023cf0f74c616f56) | [Findings](REPORT.md) · [Runs](results.jsonl) | 864 |
| Do batches of run endpoints pay? | [Follow-up](FOLLOWUP.md) · [published plan](https://github.com/htvarkali/SecondLook/commit/7f13d08c874445d54dc2bebb657f13f9239a2b7f) | [Findings](SEGMENTS.md) · [Runs](series.jsonl) | 1,728 |
| Do the gains transfer to file order? | [Transfer](RECORDED.md) · [published plan](https://github.com/htvarkali/SecondLook/commit/625c4fb34a38c6daee39acb4374402f9d12235c4) | [Findings](TRANSFER.md) · [Runs](archive.jsonl) | 576 |

The [600-episode campaign](CAMPAIGN.md) has its own [prespecified methods](https://github.com/htvarkali/SecondLook/commit/4b9a7ed78a1debe2666423843436dd625c1eec01). It reuses the encoder and policies on newly sampled image panels and includes an [archive-to-answer comparison](COSTS.md). Its 7,200 paired fits and 2,400 repeated fits on a separate clock are distinct from the three studies above.

The follow-ups reuse earlier methods or data. They use separate evaluation schedules and separate error budgets. The first three studies archive full reference trajectories and mismatch counts. The 600-episode campaign stores the reference trajectory through the latest returned index or the end on failure, plus a SHA-256 fingerprint of the complete path and a flag recording that the in-memory checks passed. The separate uninterrupted sessions retain decisions and timings. Per-arm traces were compared in memory. The cached trajectory shares native kernels with the timed methods. Small synthetic tests independently compute the full score table. The frozen Winner and Envelope routines assume a failing initial anchor, which holds in every recorded trial. For a perfect initial anchor these routines can reject a zero jump. A production caller should score the first monitored update directly in that case.

The [reuse analysis](REUSE.md) estimates how many jobs would need to share extraction for a 3% reduction. It uses measured point estimates and was added after the trials.

## Use the certificates on a score matrix

The [NumPy reference](certificates.py) takes a full score matrix, one true class per row and the classes that might change at each future step. It returns the current hit count, the first possible passing step and an upper bound for any consecutive updates to each single class. It uses lower class IDs for ties. In this example both rows are wrong and updating only class 2 cannot fix either. A pass is possible at the second update.

~~~python
from certificates import inspect_scores

result = inspect_scores(
    scores=[[0, 2, 1], [2, 0, 3]],
    labels=[0, 1],
    target=2,
    calendar=[[2], [1], [0]],
)
assert result.first_possible == 2
assert result.run_upper == (1, 1, 0)
~~~

The calendar must include every class whose score could change. If shared layers affect all classes, list them all. A possible pass still requires evaluation. This code is a portable reference, separate from the timed C++ experiment.

## Theory

* [T. Arbitrary inspection prices](UNIVERSAL.md) gives a single adaptive ordering that attains the known-count value for every count, plus a two-switch interval policy.
* [U. Adaptive lengths](LENGTHS.md) separates fixed launch fees from unconstrained price curves.
* [V. Snapshot costs](EXPIRY.md) characterizes the latest safe next check and brackets the cost of online decisions.
* [W. Hierarchies](HIERARCHY.md) derives the exact search value under nested or disjoint quotas. [The rational policy](hierarchy.py) implements the tree calculation with worked examples.
* [X. Matroid characterization](MATROID.md) identifies when the formula extends and where it fails.

## Reproduction

From this directory with Python 3.12 and NumPy, recompute the first three reports and reuse projection without images, model weights or a GPU. The campaign report additionally imports PyTorch and Pillow through the feature loader. It also runs without a GPU or the original data. The saved files are the reference. Keep assertions enabled. Recreating the figure also uses matplotlib. The full test suite includes Apple Accelerate, clang++, PyTorch and Pillow. See the protocols above for data sources and precise hardware assumptions for new timing runs.

~~~sh
python -B analysis7.py | diff -u REPORT.md -
python -B segment_report.py | diff -u SEGMENTS.md -
python -B record_report.py | diff -u TRANSFER.md -
python -B reuse.py | diff -u REUSE.md -
python -B campaign_report.py | diff -u COSTS.md -
python -B figure7.py
python -B -m unittest discover
python -B -m doctest hierarchy.py certificates.py
~~~

For a fresh end-to-end reproduction use a separate workspace. The follow-up compares input fingerprints to the saved development and evaluation records. Reuse matching inputs or place your complete fresh pilot and reference run at the corresponding paths in that separate workspace. A device or software change can affect the fingerprints and the selected parameters. No attempt to regenerate a timing clock should be expected to match recorded milliseconds exactly.
