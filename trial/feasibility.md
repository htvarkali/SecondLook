# How much time could early validation rejection save?

**Planning calculation only.** The three-look screen looks useful when a training service promises to find the first qualifying checkpoint on a dense grid. A tuned schedule that simply starts checking late can be faster if delays are acceptable. This makes first-hit fidelity and raw speed separate questions.

The [source trajectories](https://github.com/htvarkali/curvature-research/blob/main/crossings/results/paths.jsonl) have 16 starts in each cell and two disjoint panels of 1,000 images. To model 8,000 examples, give every original image four identical copies and use a uniform permutation of the 8,000 positions. This keeps empirical accuracies unchanged and makes checkpoint costs hypothetical. It supplies no new images or runs.

## Planning estimates

Modeled milliseconds per detected start, with work on all failures included. The validation grid has 16 checkpoints, every ten updates from 10 through 160. A solid reference evaluates all 8,000 examples at every scheduled checkpoint. Each screen retains all earlier predictions and verifies every possible success on the entire panel. Single looks use a 1% risk budget independently of the three-look comparison. Shown for the screens is the conservative end of the modeled interval described below.

| Cell | Dense full | Dense 512 | Dense 1,024 | Dense three looks | Tuned late full | Tuned late three looks | First hits delayed by late full |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 plain | 920 | 635 | 591 | 549 | 415 | 416 | 10/16 |
| CIFAR-10 residual | 1,684 | 1,132 | 1,058 | 964 | 758 | 749 | 7/16 |
| CIFAR-100 plain | 1,769 | 1,231 | 1,142 | 1,040 | 738 | 747 | 10/15 |
| CIFAR-100 residual | 9,849 | 5,981 | 5,526 | 4,931 | 3,922 | 3,760 | 0/5 |

The strongest dense single-look comparator among 256, 512, 1,024 and 2,048 examples is 1,024 in all four cells. Tuned late selects the start and stride separately per cell using the old pooled records. Start and stride range from 1 to 16 with step 16 always present. Minimize full-panel modeled cost per successful detection, breaking ties by fewer checks then earlier schedule tuple. The chosen check indices in table order are (8,10,12,14,16), (9,10,11,12,13,14,15,16), (14,16) and (15,16). These particular schedules preserve the count of detections in this sample. No guarantee applies to new starts. The last cell has just five detections in the planning records.

Another comparator begins checking at the earliest archived hit in its cell (6, 7, 9 or 15) and then checks every interval. This preserves every archived first hit by construction. Its modeled full-panel costs are 494, 901, 1,022 and 3,922 ms per success. This apparent capability to dominate dense screening entirely depends on whether fresh paths ever cross sooner than the archive minimum.

Charging a compulsory check on randomly initialized weights at step zero raises the tuned late full-panel cost by about 85, 131, 93 and 423 ms per detection respectively. The synthetic records never qualify at zero. A claimed speedup can therefore depend heavily on a gratuitous initial check.

## Probability and cost model

One cell uses its median setup time, median duration of ten updates, and eight times its median panel A evaluation time as a full-check price. Price partial work linearly in the number of images, adding 2 ms per early synchronization. The [CSV](feasibility.csv) also shows zero and 5 ms assumptions, the initialization check, the earliest-hit reference and endpoint-only training. True batching, transfer, launch and setup costs require actual timings.

For 30% on CIFAR-10 and 8% on CIFAR-100, inspect cumulative samples of 256, 1,024 and 3,072. At each look choose the largest integer cutoff whose cumulative probability of a rejection remains within one, two or three thirds of the 1% budget at exactly 2,400 or 640 correct overall. Numerical cutoffs are (57,270,868) and (9,60,214). Conditional on the number of prefix hits, the preceding prefix has a hypergeometric count whose distribution is independent of the unobserved remainder. Propagate the conditional probability of having passed all prior looks, multiply it by the count distribution at the current look and integrate over the rejection region. The script uses floating-point arithmetic for budgeting. Live decisions should use independently verified integer cutoffs.

An unqualified checkpoint cannot cause an early success. Thus through the first scheduled true hit, every scheduled checkpoint is reached. Compute expected work exactly in the linear model through that hit or through failure, summing expectations without assuming independence across times. Let W denote total expected work through those checkpoints, D the number of starts with a scheduled true hit, and qᵢ the rejection probability at the first such hit on start i. Let Mᵢ be a conservative cost of all later scheduled work including full validation and all three added synchronization charges. The ratio of total expected work to expected detections is bounded below by W/D and above by (W + Σ qᵢ Mᵢ)/(D − Σ qᵢ). The model assumes fixed trajectories, an order-independent prediction at each position and a uniform random order independent of those trajectories. It permits reusing the same permutation across checkpoints. These limits are model bounds, with floating-point evaluation error, and carry no sampling uncertainty.

## Live comparison checks

- Separate time to the first required checkpoint from fastest detection with unrestricted delays. Compare dense full, dense 1,024, the dense three-look rule and late full. Include equivalent sparse screens if feasible. Preserve every failed attempt. Report both time and changed or lost first hits.
- Precommit independent validation permutations per seed. Shuffle across classes and cache the same order across checkpoints. Ensure order and partial checks cannot change training or the qualifying count. Use inference mode, a matched batch shape and one untouched secondary panel. Exclude a batch-size effect with a throughput-optimized full-panel reference or an additional control.
- Pair seeds across all arms, balance order, keep first use explicit and synchronize the accelerator before stopping each clock. Include screening setup, permutation generation and any fallback work. A duplicate full arm helps identify timing variation when policy decisions match.
- Use a paired interval resampling whole starts. With a sparse denominator, report draws with zero detections. Reserving a 1% per-first-hit theoretical error probability does not establish the same empirical bound from a small set of runs.
- Bookkeeping can report how much of the apparent gain comes from fewer validation images, earlier stopping or a different checkpoint grid. A synthetic 8,000-example panel is an intentionally demanding regime. Do not generalize savings to applications with tiny or rare validation checks.

Reproduce from this directory with Python 3.12, NumPy and SciPy using `python -B feasibility.py --input /path/to/crossings/results/paths.jsonl --out feasibility.csv`. The script does not train models.
