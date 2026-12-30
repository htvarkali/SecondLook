# Paying for validation only when a checkpoint looks promising

[Design](PROTOCOL.md) · [Closest methods](RELATED.md) · [Finite-panel screen](SCREEN.md) · [Repeated opportunities](CACHE.md) · [Planning sensitivity](feasibility.md) · [Review record](https://github.com/htvarkali/curvature-research/issues/27)

## What changes

A failed checkpoint usually costs a complete validation pass. Here, a uniformly sampled prefix can reject a weak checkpoint. Any checkpoint still in contention must finish the full check. Every method trains the same CNN with the same optimizer. A speed difference therefore concerns the cost of detecting a target, with wasted training after missed hits included. The optimizer itself has not been accelerated.

The [previous study](../crossings/FINDINGS.md) saw validation reversals even during decreases in training loss. This motivates checking the whole training grid. Sparse checks are serious competitors when a delay is acceptable. The [planning estimates](feasibility.md) shaped this design using historical logs. They carry no timing verdict. Both sparse schedules get their historical selection free of charge. The fresh data are different images from the same official training archives.

## What is at stake

1. Can three partial checks save elapsed time against full monitoring at the same stopping grid, without changing the observed stops? Compare multi with dense and twin.
2. Does the extra logic beat one partial check and competitive late schedules? Report lost or delayed successes alongside elapsed cost. A monitor that wins against dense only has narrower value.
3. How should the random order be reused? The conditional minimax calculation concerns losing every qualifying opportunity. It does not optimize elapsed time or protect first hits better than a single order. The one- and two-order arms test overhead and decision fidelity. Sixteen starts per cell cannot estimate tiny error probabilities reliably.
4. What transfers? Apply the same fraction-at-risk and look sizes across four cells with fresh starts, training and validation images. Conditioning on each fixed panel is essential. These two tasks are related, the models are small and the monitoring burden is deliberately high.

The [prior-work review](RELATED.md) identifies precedents for finite-population auditing, fixed-sequence control and occupancy inequalities. There is no claim that these tools are new. The sharp repeated-opportunity formulation, its limits for ordered prefixes and the measured comparisons need independent assessment.

## Reproduction

From the repository root use Python 3.12, PyTorch, NumPy and SciPy. No dataset is needed for the synthetic tests or the offline evidence replay once released.

```sh
export PYTHONPATH=trial:crossings
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -B -m unittest discover -s trial -q
python -B trial/cache_risk.py
out="$(mktemp -d)"
python -B trial/audit.py --out "$out"
cmp "$out/analysis.json" trial/results/analysis.json
cmp "$out/REPORT.md" trial/results/REPORT.md
```

For an independent hardware replication only, follow the [archive instructions](../crossings/README.md) and use a separate empty destination on an Apple GPU with CPU fallback disabled.

```sh
python -B trial/live.py --data ../cifar-archives --out ../independent-timing
python -B trial/audit.py --input ../independent-timing --out ../independent-summary
```

Validation runs use batches up to 512, preserving gathered order within each stage. Inputs reside on device before the attempt timer. Logit finiteness, device synchronization and bit packing are charged. The warm-up performs 20 synthetic updates for each architecture under dense, one and multi with both 10 and 100 output classes. Synthetic screens traverse every look to warm all batch shapes. No measured rule uses these warm-up cutoffs. Endpoint weight checks and the independent accuracy score run after the timer. The audit tests all shared predictions observed at the same update and terminal scores against canonical order. A mismatch invalidates a positive conclusion. These checks cannot prove order invariance over all conceivable inputs. New hardware and interference can change the times. Keep the historical evidence unchanged.

The reviewed [source manifest](SOURCES.json) covers the protocol, collector, shared training and image code, exact screen, audit and analysis. The coordinator checks the approved Git revision and file digests in a fresh detached checkout before launch. The collector checks again before loading, after warm-up and at both boundaries of each attempt. A changed source stops collection at the next boundary. Receipts flush before the post-attempt check. These checks are between attempts, outside the measured policy, and also run during offline replay. They detect persistent changes, with no claim of tamper resistance.

If collection is interrupted, retain all logs and stop for review. Never rerun a completed start in a new folder. A screen rejecting a passing checkpoint at the final step is a charged failure. The audit reports this separately from discrepant predictions. The primary comparisons still require identical outcomes and first stopping times.
