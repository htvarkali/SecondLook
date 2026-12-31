# Reproducing the paper

[Read the manuscript](MANUSCRIPT.md) · [Download the PDF](MANUSCRIPT.pdf) · [Study plan](../PLAN.md) · [Next experiment](NEXT.md)

## Reproduce SecondLook

Sections 1–9 cover the main studies. Sections S1–S11 and Appendices A–M preserve the earlier evidence. Appendices N–Z contain the new proofs.

The [two-layer study](stream/README.md) covers 2,016 paired timing attempts across the M1 and Linux hosts and [1,296 fresh-seed attempts](stream/STRESS.md) against additional controls on the M1. It includes the [complete results](stream/TABLES.md), clock boundaries, compressed log verification and a no-training reproduction command. For the theoretical work, see [pricing several shared allowances and chaining snapshot deadlines](stream/SHARED.md), [exact two-level search](stream/LEVELS.md), [the small game solver](stream/GROUPS.md), [the scope of the Lean checks](stream/proofs/README.md) and [questions for outside reviewers](stream/REVIEW.md).

Two additional M1 studies ask whether a price range predicts a useful policy on new inputs. The [transfer test](stream/OUTCOMES9.md) covers 1,440 attempts. The [replay](stream/REPLAY9.md) motivated [720 new attempts](stream/SHIFT_RESULTS9.md) on the same panels to isolate the cost of skipping the ranking. See the [commands and chronology](stream/README.md#can-a-development-replay-predict-when-a-window-helps).

See the MovieLens [joint training](retrieval/REPORT.md) and [personalization replay](retrieval/REPLAY.md) studies for 392 and 1,176 matched attempts respectively. The reported timing comparisons can be reconstructed without the source archive. New training requires the [licensed MovieLens archive](https://grouplens.org/datasets/movielens/1m/) kept outside the repository. Native tests need the Apple silicon environment in the [protocol](retrieval/PROTOCOL.md). Mathematical tests use NumPy and SciPy. The plot requires Matplotlib.

~~~sh
cd synthesis/retrieval
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis_rank.py
python analysis_online.py
python oracle.py
python ceiling.py
python -m unittest discover
python figure_online.py
~~~

The [literature audit](retrieval/PRIOR.md) explains where the results overlap prior work. The [fixed-order program](retrieval/FIXED.md) and [sharp bound](retrieval/SHARP.md) concern a capped search game. The [hindsight planner](retrieval/ORACLE.md) concerns updates that invalidate one user's ranking at a time.

Use the [dense experiment guide](dense/README.md) for the 288-attempt Covertype replay, the quota sampler and the paired purchase check. The [dense results](dense/REPORT.md) give all comparison intervals, costs and turnover violations.

Start with the [two-processor AG News guide](scale/README.md) to reproduce all 648 timings from recorded clocks, recover the pilot policies and check the new search results. The [full tables](scale/REPORT.md) include each endpoint and paired interval.

For the three image campaign studies, start with the [cache and arithmetic guide](cache/README.md). It includes the new data attribution, original freezes, tests, audit commands, software versions and cross-checks. The [first campaign](cache/REPORT.md), [implementation intervention](fast/REPORT.md) and [reused tables](warm/REPORT.md) report every comparison. The first two share panels. The third holds out a new subset of the same sources with no overlap with earlier campaign validation panels. All three use separate seeds.


The earlier analysis concerns the break-even price of a partial validation check. The twelve archived distributions, five earlier studies, synthetic timing replay and new priority study answer different questions. All timing measurements use one Mac. The public archive includes the failures and the forecasts committed before the new evaluation began.

| Question | Argument | Reproduction |
|---|---|---|
| When does a changed ranking avoid an actual batch? | [Order invariance and cost bound](scale/MOVE.md) | [Paired evidence](scale/REPORT.md) and [order diagnostic](scale/diagnose.py) |
| What is the cost of replacing old errors? | [Search game](scale/REPAIR.md) and [batched decisions](scale/BATCH.md) | [Exact calculations](scale/pricing.py) and [tests](scale/README.md) |
| How many visits can pay at a positive price? | [Monotone envelope, depth and exact dual](boundary/MONOTONE.md) | [Gaussian limit](boundary/LIMIT.md) |
| Can a ranking cover its own costs? | [Sharp credit and price floor](cache/QUALITY.md) | [Empirical profiles](cache/TRANSFER.md) and [code](cache/transfer.py) |
| Can a policy adapt across hidden counts? | [Finite minimax theorem](cache/MINIMAX.md) | [Rational checks](cache/minimax.py) |
| Can the decisions stay identical at lower cost? | [Interval arithmetic proof](fast/CUTOFF.md) | [Design](fast/PROTOCOL.md) and [paired timings](fast/REPORT.md) |
| What does adapting the time buy? | [Limit proof](boundary/LIMIT.md) and [no-gain regions](boundary/UPPER.md) | [Strict witness](boundary/LOWER.md) and [rational certificate](boundary/lower.py) |
| What does a known group buy? | [Sharp envelope](boundary/SIDE.md) | [Finite upper bound](priority/PRICES.md) and [same-ranking control](priority/FIXED_ORDER.md) |
| Did ranking save time? | [New study](priority/REPORT.md) | [Offline audit](priority/README.md) and [scheduling comparison](priority/SCHEDULES.md) |
| How far can we transfer scores? | [Clustered confidence band](boundary/TRANSFER.md) | [Finite checks](boundary/test_transfer.py) |
| What can a paid look earn? | [Sharp bounds and learning from starts](PRICE.md) | [Numerical diagnostics](price/price.py) |
| When do uniform panels behave differently? | [Finite and asymptotic results](PANELS.md) | [Linear verifier](price/certify.py) and [launch verifier](price/affine.py) |
| What if every intermediate result were free? | [Risk-spending proof](SPENDING.md) | [Conditional bounds](MULTIPLE.md) |
| What happened in training? | [Study accounting and late starts](EVIDENCE.md) | [Archived replay](price/archive.json) |
| Do forecasts transfer to measured costs? | [Frozen design](dial/PROTOCOL.md) and [release](https://github.com/htvarkali/SecondLook/commit/845ff9741f33e97d9c5384d1ef93cf250dc7a6d2) | [Analysis](dial/README.md) and [independent verifier](dial/verify.py) |

### Reproduce the search and first-crossing studies

See [sequential](sequential/README.md) for design and freeze commits, forecast scoring, the first 3,168 new timed attempts, the 600-episode campaign on each image corpus and exact mathematical tests. With Python 3.12 and NumPy, run these public-record checks from the repository root. The full native experiment tests additionally require Apple Accelerate, clang++, Pillow and PyTorch.

~~~sh
cd synthesis/sequential
python -B -m unittest test_results7 test_matroid test_hierarchy test_policy test_lengths test_universal test_expiry test_decision test_certificates
python -B -m doctest hierarchy.py certificates.py
cd ../..
~~~

### Reproduce the earlier material offline

Start at the repository root. The recorded timing environment used Python 3.12.4, NumPy 2.6.0, SciPy 1.18.1 and PyTorch 2.16.0. Figure generation used Matplotlib 3.11.2. The independent timing replay uses only NumPy and the standard library. Tests of the timing implementation also require PyTorch and pytest. No image download, model training or device timing is needed to audit the release.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B synthesis/boundary/upper.py
python -B synthesis/boundary/lower.py
python -B -m unittest discover -s synthesis/boundary
python -B -m unittest discover -s synthesis/priority
python -B synthesis/priority/analyze.py --audit-forecast | diff -u synthesis/priority/summary.json -
python -B synthesis/priority/price_limits.py | diff -u synthesis/priority/frontier.json -
python -B synthesis/priority/fixed_order.py | diff -u synthesis/priority/fixed_order.json -
python -B synthesis/priority/schedules.py | diff -u synthesis/priority/schedules.json -
python -B synthesis/priority/figure.py
python -B synthesis/price/certify.py
python -B synthesis/price/affine.py
python -B synthesis/dial/verify.py --predictions-sha256 5759216125a520301491d5470e6541f7fe759f3669941e069ff12c4a5cfb1d70
python -B -m unittest discover -s synthesis/price
python -B -m unittest discover -s synthesis -p test_build_paper.py
DIAL_PROJECT="$PWD" python -B -m pytest -q -p no:cacheprovider synthesis/dial/test_dial.py
~~~

To regenerate the retrospective estimates, supply an unused destination path. The floating-point optimizer illustrates the scale of the gap. The two separate integer verifiers establish upper bounds without relying on convergence of an optimizer.

~~~sh
scratch="$(mktemp -d)"
python -B synthesis/price/archive.py . "$scratch/archive.json"
cmp "$scratch/archive.json" synthesis/price/archive.json
python -B synthesis/price/price.py
python -B synthesis/price/figures.py
~~~

The last command regenerates the three PNG and PDF figures in place. Numeric output and plots can vary with library versions. The original frozen inputs are pinned by file hashes. The timing runner refuses to overwrite a completed phase. Its raw evidence stays in the repository. Only the read-only verifier is needed for replay.

### Earlier results and supporting studies

| Question | Proof or protocol | Evidence |
|---|---|---|
| Can randomized lengths or a missed hit overcome the one-look limit? | [Sharp factors and ratio after misses](THEORY.md) · [Prior art](PRIOR.md) | [Measured prices and archived paths](BOUNDS.md) |
| Can adaptive jumps help if intermediate reads are free? | [Dominance, dual and sharpness](SPENDING.md) · [Precedents](SPENDING_PRIOR.md) | [Conditional upper bounds](MULTIPLE.md) |
| Is the numerical factor new? | [Prophet-inequality reduction](FACTOR.md) | [Where linear prices force a gap](LINEAR.md) · [Exact finite checks](LINEAR_CHECK.md) · [1% numerical certificates](GRID_BOUND.md) |
| What if decisions omit whole checkpoints? | [Conditional coverage and joint scheduling](GRID.md) · [Prior art](GRID_PRIOR.md) | [Synthetic optimizer](COUPLED.md) · [Replay of 208 starts](SCHEDULE.md) |
| How much screening remains after a late start? | [Scripted timing pilot](overlap/PREREG.md) | [Failed forecast and overlap bounds](overlap/README.md) |
| Can a late start beat the two-look rule? | [Partial identification with missed hits](recovery/README.md) | [Replication receipts](../replicate/results/attempts.jsonl) |
| When does a screen save time, and when should we abstain? | [Rule written before the forecasts](predict/DECLARED.md) | [Archived replay and earlier failures](predict/README.md) |
| How strong should a residual control be? | [AdamW by validation batch size](CONTROL.md) | [Same-host CPU and MPS](BACKEND.md) |
| Is the opportunity large at 55% on a wider network? | [Frozen development design](../transferlab/PROTOCOL.md) | [Negative result](../transferlab/results/REPORT.md) · [Costs](../transferlab/results/NOTES.md) |
| Could changing the target create apparent room to save time? | [Post hoc grid comparison](OPPORTUNITY.md) | [Raw checkpoints](../transferlab/results/attempts.jsonl) |

[Review responses](GRID-REVIEW.md) · [Vanishing-risk appendix](GROWING.md)

### Offline verification

Use the repository root, Python 3.12 with NumPy, SciPy and PyTorch. The replay requires no data download or training. The order of these directories matters because earlier studies have different modules called frontier.

```sh
export PYTHONPATH=synthesis:transferlab:plaincheck:replicate:readcost:syncstudy:late:trial:crossings
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s synthesis
python -B -m unittest discover -s transferlab
python -B synthesis/estimate.py | diff - synthesis/BOUNDS.md
python -B synthesis/spending.py | diff - synthesis/MULTIPLE.md
python -B synthesis/opportunity.py transferlab/results | diff - synthesis/OPPORTUNITY.md
python -B synthesis/grid_bound.py | diff - synthesis/GRID_BOUND.md
python -B synthesis/linear_check.py | diff - synthesis/LINEAR_CHECK.md
python -B synthesis/schedule.py | diff - synthesis/SCHEDULE.md
python -B synthesis/coupled.py | diff - synthesis/COUPLED.md
python -B synthesis/full_control.py | diff - synthesis/CONTROL.md
python -B synthesis/backend.py | diff - synthesis/BACKEND.md
python -B transferlab/analyze.py transferlab/results | diff - transferlab/results/REPORT.md
```

The one-look tests compare 90 small panels against unrestricted randomized count rules, with and without a conditional cap. The sequential tests compare 120 cases against a separate linear program over binary histories. The scheduling tests enumerate all nonempty subsets on the two development grids. The original trial files and the analytical core in frontier.py stay frozen at [the design commit](https://github.com/htvarkali/second-look/commit/4dfede901ec7f98e6a920d76a6335ac34a54a96f). The low-level ceiling routine assumes valid nonnegative integer prices and a proper target. Use the audited analysis entry points. Prices differ by run and do not provide universal hardware floors.

The synthetic measurements in defer.py and the --measure modes of backend.py and full_control.py need native Apple MPS and PYTORCH_ENABLE_MPS_FALLBACK=0. The committed prices are the input to the reproducible calculations. Any new price sample belongs in a separate study.

## Building the manuscript

The PDF uses the single-column A4 layout of the [Springer Nature LaTeX template](https://www.springernature.com/la/authors/campaigns/latex-author-support). The manuscript and 24 appendix files supply the text and equations. [references.json](references.json) supplies publication details for the linked literature in citation order. The earlier Boolean-network paper in `paper/` is a separate research direction.

Use Python 3.10 or later, Tectonic with a populated package cache and a local copy of `sn-jnl.cls` from the template. This build uses the class dated 2019/11/18 v0.1 with `sn-mathphys-num`. A different class version may change page breaks. Set `SN_JNL_CLASS` to its path, place it beside the manuscript, or pass the path explicitly.

```sh
python3 -B synthesis/build_paper.py --appendices \
  --class-file /path/to/sn-jnl.cls --tex-output /tmp/paper.tex \
  synthesis/MANUSCRIPT.md /tmp/paper.pdf
```

The build runs offline. To edit the standalone LaTeX version, keep the generated `paper.tex`, `sn-jnl.cls` and the nine PDF files from `synthesis/figures/` in one directory. References are included in the TeX source.
