# How much is adaptive validation worth?

[Strict separation](SEPARATION.md) · [All schedules](COMPARISON.md) · [Decision problem and proof](CAP.md) · [Prospective GPU protocol](PROTOCOL.md) · [Prior work](../review2026/README.md)

We train until the first validated checkpoint on the late grid. A partial validation can reject a checkpoint early. It can also delay training by forcing the CPU to wait for the GPU. There are three different comparisons.

1. Hold the rejection thresholds fixed, vary the observation times, and compare with every subset of eleven possible reads. See the [approved path experiment](../frontiers/results/probe-5/NOTE.md), [mask table](post/roster.csv) and [stronger fixed-order comparison](post/flexible.json).
2. Fit thresholds and observation times **together**. Bound how much more expected benefit any policy on that grid could achieve, even one allowed to choose rejection regions outside the fitted family.
3. Charge actual elapsed time from a fresh start through a verified hit. The optimized control performs a single fused read per late check. It can beat every screen if waiting, permutation or small GPU batches cost too much.

## What the extra flexibility buys

On each development distribution we can bound the value of **every** randomized fixed-order policy even with flexible rejection and early completion. Committing only the first two possible lengths costs at least 23.95 and 16.32 image equivalents per check respectively. The [proof](SEPARATION.md) includes an eight-image example with a strict advantage of 1/56. The small example has no missed hits. The larger fitted policies can miss.

## Development certificate

The model prices one extra read at 250 image equivalents and a missed passing check at 6,000. These are experimental prices. One image equivalent is one scored validation example in the model. The settings imply no conversion to milliseconds. Six earlier trajectories per dataset supply an empirical distribution of late validation counts, truncated at the first passing check.

| Development task | Checks | Certified net value per check | Upper bound on possible improvement | Break-even price per extra read |
|---|---:|---:|---:|---:|
| Noisy CIFAR-100 | 18 | 1,090.133426 | 5.89 × 10⁻¹⁰ | 1,223.37 |
| Downsampled Tiny ImageNet | 37 | 1,193.020177 | 1.41 × 10⁻⁹ | 1,369.03 |

The [exact fractions](cert.json) certify the gap for each empirical distribution under the stated model. The [price curve](curve.csv) varies the price with the policy held fixed. Neither calculation establishes that these prices fit a specific device. The small gap says little about unseen checkpoints, training time or convergence. A distribution learned from six trajectories can be a poor approximation.

[frontier.py](frontier.py) searches numerically and checks the resulting policies and dual bound with integer arithmetic. [lp_reference.py](lp_reference.py) solves a separate flow problem with a constraint at every passing count for small panels. The [examples](test_lp.py) include a tight bound and a case where the sufficient restriction loses value. In the latter the capped optimum is 1.5, the unrestricted optimum is 13/8, and the target-only dual upper bound is 2. The cap and the relaxation can each be loose. The 1% guarantee on the fitted policies concerns one first passing checkpoint under the assumptions in [CAP.md](CAP.md).

## Reproduce from the repository root

Use the [GPU study environment](../syncstudy/README.md). The commands below perform offline checks. Each output path must be new.

```sh
export PYTHONPATH=readcost:syncstudy:late:trial:crossings
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
python -B -m unittest discover -s readcost -q
python -B readcost/roster.py . "$tmp/post"
python -B readcost/flexible.py . "$tmp/post/flexible.json"
python -B readcost/transfer_check.py . "$tmp/post/transfer.json"
diff -r readcost/post "$tmp/post"
python -B readcost/plot_masks.py "$tmp/masks.png"
python -B readcost/development.py . "$tmp/cert.json"
python -B readcost/commitment.py "$tmp/commitment.json"
python -B readcost/cost_curve.py "$tmp/curve.csv"
python -B readcost/read_rules.py . "$tmp/policies.json"
for name in cert.json commitment.json curve.csv policies.json; do cmp "readcost/$name" "$tmp/$name"; done
python -B -c 'import read_live; print(len(read_live.frozen()), "verified inputs")'
```

[read_live.py](read_live.py) requires local copies of both raw datasets and Apple MPS. Only the prospective protocol defines the primary trial. Once released, reproduce the [summary](read_stats.py) from the receipts by running `python -B readcost/read_replay.py --input readcost/results --out "$tmp/replay"` and comparing REPORT.md and analysis.json. Replay requires no additional training.
