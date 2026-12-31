# Validation when both layers learn

The [registered design](PROTOCOL.md) fixes the learner, controls and analysis. Read [the results](TABLES.md) together with [the source comparison](PRIOR.md). The exact question is when a score first clears an accuracy target. A user willing to miss an earlier pass should look at Delay in the timing table.

## Evidence trail

1. [Design and manual CPU workflow](https://github.com/htvarkali/SecondLook/commit/a36b4a0484facf1df3b25f58a324bc9199bdf2d0) preceded development. [Dataset preparation](DATA.md) details both archives, earlier exposure and the development split.
2. [Frozen policies](https://github.com/htvarkali/SecondLook/commit/c70808f976e9e2df402d6f79a1f98b65b59690df) preceded both evaluations. [pilot.json](pilot.json) stores five development trajectories per dataset, the candidate times and choices. The file-order grid stores first hits. Full development curves cover shuffled input only.
3. [Local timings](m1.json) and [Linux timings](linux.json) use the same split, seeds and lock. The [manual Linux run](https://github.com/htvarkali/SecondLook/actions/runs/53045906576) used a standard public runner, a pinned NumPy wheel and read-only repository access. Run logs have limited retention. The archived evidence includes its metadata. No workflow runs on push or on a timer for this study.

Both design reviews and both lock reviews were internal Codex checks. This is replication of one implementation on two machines. Both CPUs were non-isolated. A graphics application was active during local preparation. Background activity during the actual measurements was not logged. The records retain the long observations. The Linux host used the M1 choices without local tuning. No outside investigator collected the measurements.

## Recompute without training

Run from this directory with CPython 3.12 and NumPy 2.6.0. The figure uses Matplotlib. The neural learner tests compile C++17. Apple uses Accelerate. On x86-64 Linux use the NumPy wheel pinned in the [workflow](../../.github/workflows/stream-check.yml), which exports the OpenBLAS ILP64 interface used here. The numerical group solver uses SciPy.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B report8.py > /tmp/secondlook-report.md
diff -u TABLES.md /tmp/secondlook-report.md
python -B -m unittest discover -s .
python -B figure8.py
~~~

[report8.py](report8.py) checks source digests, development choices, paired orders, first hits and passing counts against the saved dense replay. The bootstrap recomputes the fastest control in each draw. [test_engine8.py](test_engine8.py) compares individual logits on small synthetic inputs with a separate NumPy training implementation. The large dense replays use the same C++ learner and readout as the timed runs with direct recomputation of the first layer.

In each JSON row, runs appear in measurement order. The field ns includes setup, training, validation and local teardown in the native call. The field hit is the first passing update, or zero on exhaustion. The field correct records the passing count only. The fields checks, seen and dense count panels inspected, rows scored and rows rebuilt directly. The field pairs counts inner products bought between validation rows and training examples, while propagated counts those applied to cached preactivations. The sort_ns timer covers ordering and moving data within the larger clock. The audit list gives dense counts at every eligible checkpoint even beyond the return time.

## Replication with new timings

Use a fresh output path. Supply the two verified ZIP files in a directory outside the repository, or permit the loader to retrieve them from UCI. The second command uses the published lock even if new development timings select different settings.

~~~sh
python -B study8.py pilot /tmp/secondlook-data --out /tmp/secondlook-dev.json
python -B study8.py test /tmp/secondlook-data --out /tmp/secondlook-replication.json
~~~

For the historical Linux run the CI command emitted compressed, numbered chunks. To reconstruct the record while logs remain available, save the workflow log and run the following. Restore checks the uncompressed SHA-256 before writing to a new path.

~~~sh
python -B study8.py restore /tmp/secondlook-run.log --out /tmp/secondlook-restored.json
cmp linux.json /tmp/secondlook-restored.json
~~~

## Theory and scope

[Shared allowances and snapshot deadlines](SHARED.md) treats one extra miss per group with a global cap, solves the auxiliary bidding problem and constructs a sequence of uncertain deadlines. [Two private guarantees](LEVELS.md) derives the exact optimal search in the two-level setting and a bound for more general classes. [A small solver](GROUPS.md) works out a three-level instance. These are inspection and snapshot models. The timing experiment has additional information from the training updates.

The [proof guide](proofs/README.md) identifies the exact Lean statements and remaining mathematical steps. The [review checklist](REVIEW.md) identifies specific questions still requiring outside assessment.

## What a common order buys

This is an exploratory analysis after the timed study. The [row-reuse proof](LOCALITY.md) fixes the number of row visits at each check. Under the two available first-layer kernels, holding one order between full inspections attains the minimum arithmetic demand. Neither forecasting which examples are likely errors nor charging elapsed time is part of that minimum. Both can matter more than this cost in practice.

To verify [the multiplication accounting](ACCOUNT.md) directly from [the reconstructed demands](demand8.json), run

~~~sh
python -B account8.py > /tmp/secondlook-account.md
diff -u ACCOUNT.md /tmp/secondlook-account.md
~~~

For a deeper check, use the two original archives. Run the separate NumPy implementation of backpropagation and full-panel inference to reconstruct demand. This is an untimed audit of the same seeds and frozen policies. The script reads the fixed training order and weight initialization from the shared input generator. It independently computes all subsequent weights, scores, error counts and tile cutoffs. The published demand file contains counts only.

~~~sh
python -B demand8.py /tmp/secondlook-data --out /tmp/secondlook-demands.json
cmp demand8.json /tmp/secondlook-demands.json
~~~

Each checkpoint's demand is the number of distinct rows inspected. A closed-form lower bound uses just two sliding maxima at the adjacent integer widths bracketing the rebuild price divided by the per-interval refresh cost. A separate tile simulation reconstructs dense visits, purchased cross-products and applied updates. It checks that the measured multiplication count equals the minimum plus forced rebuild and wasted product costs for every arm and start. Operations are inferred from archived counters. No new timing or choice of policy enters this comparison.

## A test against the minimum-product controls

[The new design](https://github.com/htvarkali/SecondLook/commit/cbc8f3f2ba87d39a1448f011bd94d09008c4e6ae) fixed the follow-up after the arithmetic audit. The [lock](https://github.com/htvarkali/SecondLook/commit/ca169bf8f0f987ae3764b845536aee61d4964856) records all 54 configurations before the fresh starts. No tuning took place. The 1,296 [follow-up records](stress.json) reuse the M1, panels and targets. They add two arithmetic-minimizing controls. [The results](STRESS.md) include the comparison with all controls and the comparison with the same inspection order. This additional test used one machine.

~~~sh
python -B result8.py > /tmp/secondlook-followup.md
diff -u STRESS.md /tmp/secondlook-followup.md
~~~

See [FLOOR.md](FLOOR.md) for rerunning the training on this host. The full trial records counts through the first pass, then fills remaining checks with minus one. Each exact arm must reproduce that index and passing count. A later pass returned by Delay is outside the original Full trace when it missed that pass. The follow-up does not include a separate audit of that later model.

## Can a development replay predict when a window helps?

The [transfer protocol](https://github.com/htvarkali/SecondLook/commit/d65f41bc7c6d442ed4dd5e1ea377dc8cf1e768d4) and [policy freeze](https://github.com/htvarkali/SecondLook/commit/b1dd9bcd2371dad3f8054deb970c667df21d6499) precede the [1,440 evaluation records](transfer9.json). The [forecast](OUTCOMES9.md) failed to beat a constant negative forecast on six dependent conditions. A [separate NumPy replay](REPLAY9.md) explained why the apparent advantage against a later start on digits could depend on a skipped ranking. That comparison motivated a [new design](https://github.com/htvarkali/SecondLook/commit/84e6bc6d81f8bc3b95c112e529587d973744cce2), [frozen intervention](https://github.com/htvarkali/SecondLook/commit/4df5084c42ac38969e4a06b46cafd27a8e2043ff) and [720 additional timed attempts](shift9.json). The [ranking comparison](SHIFT_RESULTS9.md) uses different seeds on the same data. All reviews were internal.

The table commands and tests below need no downloads. The optional last two commands use the [original data](DATA9.md) to repeat the independent forward pass, derive row visits from errors and check the totals.

~~~sh
python -B assess9.py | cmp OUTCOMES9.md -
python -B replay9.py | cmp REPLAY9.md -
python -B shift_report9.py | cmp SHIFT_RESULTS9.md -
python -B -m unittest test_choice9 test_cost9 test_data9 test_assess9 test_shift9
python -B replay9.py --data /tmp/secondlook-data --out /tmp/replay9.json
cmp replay9.json /tmp/replay9.json
~~~
