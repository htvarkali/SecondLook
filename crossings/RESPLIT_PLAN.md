# Does the validation split change the result?

**Exploratory sensitivity analysis of the released 64 starts.** The original rule failed. The [post hoc price map](results/MAP.md) then found panel-specific cases where disclosing only next-support misses was insufficient. Those observations motivated this follow-up. The goal is to measure sensitivity to image assignment within this exact pool. The procedure cannot rescue the primary result, establish a population effect or show practical speed.

## Fixed procedure

1. Pool panels A and B separately for each task. Each pool contains 2,000 images in known class blocks. For each draw and class, randomly permute the 2m pooled positions, with m = 1,000 divided by the number of classes. Put the first m positions in A and the remainder in B. Use NumPy PCG64(263119) for CIFAR-10 and PCG64(263120) for CIFAR-100. Consume successive permutations in ascending class order within each draw. Make exactly 256 draws per task. Draws with the same index form one joint comparison.
2. Assign an image to the same panel across all seeds, checkpoints and both architectures of its task. Use the recorded bit vectors in split order. No resampling of starts, refitting, tuning, extra training or test images. Check every new A+B count against the original total. Keep the original full training loss series.
3. In each draw redo the [exact event selection](PROTOCOL.md) on A from scratch, then check that draw’s B at the selected time and threshold. Report A candidates, B confirmations, the original cell threshold of four and the original overall threshold of three cells. The original records remain unchanged.
4. Separately compute the support verification category from the [map](results/MAP.md) for each panel at all three original fixed targets per task. Use the original measured prices unchanged in every draw. Record whether extra misses outside the next support point are necessary on A, on B, and on both at the same target. Recompute support for each panel and target. Record no-hit panels and suboptimal support explicitly.
5. Keep per-draw counts and statuses. Report all four cells and all 12 cell–target combinations. Give total counts out of 256 draws and the across-draw range and median of the event counts. No search for cutoffs or additional draws based on outcomes.

## Interpretation and review

A draw samples the split of the same fixed images. It is neither a new set of weights nor a new population sample. Estimates describe Monte Carlo variability under this reassignment rule. The original split and all draws share the same experimental evidence. Counts can differ from the original even when the training path is identical. No significance tests or claims of independent confirmation.

Claude and Codex review this plan and its implementation before automatic computation. They review both generated outputs before a release to main. A material defect pauses the cycle. The next stage is manuscript integration followed by a new assessment of remaining scientific gaps.

To replay after release, use the [analysis environment](REPRODUCE.md) and run from the repository root.

```sh
out="$(mktemp -d)"
PYTHONPATH=crossings:notes/validation python -B crossings/resplit.py --out "$out"
cmp "$out/draws.jsonl" crossings/results/draws.jsonl
cmp "$out/RESPLIT.md" crossings/results/RESPLIT.md
```
