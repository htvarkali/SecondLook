# Reproducing the campaign comparisons

[Cache report](REPORT.md) · [Faster arithmetic](../fast/REPORT.md) · [Reused tables](../warm/REPORT.md) · [Cost proof](QUALITY.md) · [Empirical profiles](TRANSFER.md) · [Comparison to earlier methods](RELATED.md)

The first study has 256 paired training seeds across two tasks and eight strategies. The second has 384 new seeds and twelve strategies. A third study has 320 new seeds, ten strategies and rotated panels. The 9,856 timed attempts are paired measurements on 960 distinct initializations in 120 task-specific campaigns. Each eight-start campaign shares a panel and history within an arm. The second study deliberately changes the table implementation while reusing the earlier frozen policy choices and panels. The third charges for every new threshold table and keeps that table across later campaigns. All evaluation starts are retained.

## Order of evidence

1. The [design](https://github.com/htvarkali/SecondLook/commit/120bc0e57f55b6be5c8448a4f2e2f7585e0c3716) preceded development. Only training files were used. We set the two accuracy targets from 28 development trajectories. The [collector](campaign.py) records how those trajectories supplied the two historical models and the twelve remaining starts per task.
2. The [freeze](https://github.com/htvarkali/SecondLook/commit/19cee16f609645a2067f46ddea4ff6fe12df4e5d) committed the selected policies, tariff samples, scores, planned analysis and tests. The [first evidence](https://github.com/htvarkali/SecondLook/commit/5820388a6949e36dc8993c160c7f3efa75d341e8) failed both timing criteria. The [cost reconstruction](TRANSFER.md) was developed after seeing those results.
3. The [next design and transfer](https://github.com/htvarkali/SecondLook/commit/89e7a875c237424773d9d5de92a4b493cee41c12) froze the exact table intervention and its delayed controls. Every strategy paid for its own preparation inside its campaign. No outcome from the first study is in the second confidence intervals.
4. The [table reuse design](https://github.com/htvarkali/SecondLook/commit/4b458bc732f5eb7f6ab361d1c2a9ba937e9b09f9) preceded the third study. It reassigned some earlier training items to validation and changed the test of first-hit agreement. It estimates performance when a deployment keeps tables and still pays to learn every ranking. It cannot overwrite either earlier outcome.

Checks were conducted by internal Codex reviewers. There was no external peer review or independent hardware replication.

## Recompute from receipts

Use a clean checkout at the repository root. The original runtime was Python 3.12.4 with NumPy 2.6.0 and PyTorch 2.16.0 on one arm64 Apple M1. For offline replay use NumPy, a standard Python interpreter and the repository. PyTorch is needed for collector tests. Matplotlib is needed for the derived figure.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
D="$(mktemp -d)"
python -B synthesis/cache/audit.py --verify > "$D/cache.json"
diff -u synthesis/cache/summary.json "$D/cache.json"
python -B synthesis/cache/quality.py
python -B synthesis/cache/transfer.py
python -B synthesis/cache/minimax.py
python -B -m unittest discover -s synthesis/cache
python -B synthesis/fast/analyze_fast.py --portable > "$D/fast.json"
diff -u synthesis/fast/summary.json "$D/fast.json"
python -B synthesis/fast/report.py > "$D/report.md"
diff -u synthesis/fast/REPORT.md "$D/report.md"
python -B synthesis/fast/figure.py
python -B synthesis/warm/analysis.py > "$D/warm.json"
diff -u synthesis/warm/summary.json "$D/warm.json"
python -B synthesis/warm/report_warm.py > "$D/report-warm.md"
diff -u synthesis/warm/REPORT.md "$D/report-warm.md"
~~~

The [cache audit](audit.py) checks all file digests, phase order, prices, selected policy scores, permutation construction, stopping and decision paths, counts and billed clocks. It does not refit the entire search. It checks cached margin signs against observed classifications where nonzero and reconstructs ranks from the stored scores. Full raw logits were not retained. A digest authenticates correspondence to the archived bytes, not the physical accuracy of a clock.

The [implementation audit](../fast/analyze_fast.py) compares the original and optimized transcripts. The portable option skips binary identification. With no library in the environment it uses Python for both table calls. To cross-check each entry using a fresh native library, follow the [build instructions](../fast/CUTOFF.md), keep SECONDLOOK_CUTOFF_LIB set to the trusted local build and run the portable command again. Run without the portable option to require the exact recorded library digest. Build identity can differ across compiler versions or paths. The timed executable is outside version control.

~~~sh
python -B -m unittest discover -s synthesis/fast
python -B -m unittest discover -s synthesis/warm
~~~

The [reuse audit](../warm/analysis.py) independently reconstructs requests, misses and hits, digests each requested table with the reference implementation and replays first hits and charged totals. The all-campaign comparison includes the empty initial store. The later-campaign intervals exclude its first bill. Use [Apple Clang 21.0.0 build settings](../fast/CUTOFF.md) or the documented portable alternative.

## Inputs for a separate hardware replication

The raw images stay outside Git. Prepare one directory per source, each containing the official gzip files train-images-idx3-ubyte.gz and train-labels-idx1-ubyte.gz. The loader verifies checksums against the archive, reads the IDX headers and never uses the public test set.

* [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) by Han Xiao, Kashif Rasul and Roland Vollgraf, Zalando Research.
* [Kuzushiji-MNIST](https://github.com/rois-codh/kmnist) by the Center for Open Data in the Humanities, ROIS, and the National Institute of Japanese Literature. See [Clanuwat et al.](https://arxiv.org/abs/1812.01718) and the [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/). Use the official [images](https://codh.rois.ac.jp/kmnist/dataset/kmnist/train-images-idx3-ubyte.gz) and [labels](https://codh.rois.ac.jp/kmnist/dataset/kmnist/train-labels-idx1-ubyte.gz).

Set FASHION and KMNIST to the directories above. These commands illustrate a separate rerun at the existing freeze, in a matching software environment. Do not rerun into a published evidence directory. The collectors refuse existing output paths. A replication on a new software stack requires its own versioned protocol, provenance and performance tests. Exact clock values depend on device and load.

~~~sh
F=synthesis/cache/development/freeze.json
H=0e620e7adc8f36398c09ec4271a72e8dec408adcaaf341f30a679ec3a1c3c2c6
python -B synthesis/cache/campaign.py evaluate --fashion "$FASHION" --kmnist "$KMNIST" \
  --out "$D/cache-replication" --freeze "$F" --anchor "$H"
python -B synthesis/fast/collect.py --fashion "$FASHION" --kmnist "$KMNIST" \
  --out "$D/fast-replication"
python -B synthesis/fast/analyze_fast.py --folder "$D/fast-replication" > "$D/replication.json"
python -B synthesis/warm/runner.py --fashion "$FASHION" --kmnist "$KMNIST" \
  --out "$D/warm-replication"
python -B synthesis/warm/analysis.py --folder "$D/warm-replication" > "$D/warm-replication.json"
~~~

To reproduce the original tuning stage separately, run the cache collector with develop, both data paths and a fresh output directory, omitting the freeze and anchor. It measures new chunk prices so its selected policies may differ. A new claim of prospective performance requires publishing those new choices before evaluating fresh campaigns.
