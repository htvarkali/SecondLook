# When does the next validation check leave a gap?

**Exploratory follow-up.** The [fixed-target analysis](REPORT.md) found a case on panel A where a schedule was optimal but disclosing misses at the next support point could not prove this. We therefore examined *every* positive accuracy count k from 1 to 1,000 and every nonnegative relative price. This uses the same starts, answers a post hoc question, and leaves the original criterion unchanged.

## At the observed component prices

Each row partitions 1,000 possible target counts. Prices use the original medians of a ten-update interval and one panel A check for that cell. Support checks both endpoints and all distinct first-hit times for that panel at that target.

| Cell | Panel | No hit | Support loses | First hits suffice | Next sufficient, first hits insufficient | Outside required | Outside targets k |
|---|---|---:|---:|---:|---:|---:|---|
| CIFAR-10 plain | A | 596 | 128 | 248 | 5 | 23 | 327–331, 384–401 |
| CIFAR-10 plain | B | 600 | 141 | 224 | 34 | 1 | 359 |
| CIFAR-10 residual | A | 585 | 136 | 214 | 65 | 0 | — |
| CIFAR-10 residual | B | 614 | 146 | 205 | 27 | 8 | 287–288, 367–372 |
| CIFAR-100 plain | A | 892 | 46 | 52 | 10 | 0 | — |
| CIFAR-100 plain | B | 895 | 70 | 32 | 2 | 1 | 75 |
| CIFAR-100 residual | A | 915 | 47 | 21 | 16 | 1 | 37 |
| CIFAR-100 residual | B | 904 | 45 | 38 | 10 | 3 | 64–65, 83 |

**Outside required** means the full log proves support optimal but even disclosing every true miss at the next support time on every interior first-hit row is insufficient. Some other post-hit cell is necessary. Such a cell may be earlier or later than the next support time. This is a claim about evidence under unrestricted binary completions. If feasible trajectories obey more constraints, the answer can change.

## Is the same type of evidence required on both panels?

Entries give *all* qualifying target counts, inclusive, out of 1,000. A dash denotes none. The second column uses measured component prices. The third allows any common price at each target, including prices far from the observations. The two panels can have different first hits and schedules. The third column only requires the same price within a target.

| Cell | Both require outside evidence at measured price | Both require it at some common price |
|---|---|---|
| CIFAR-10 plain | — | — |
| CIFAR-10 residual | — | — |
| CIFAR-100 plain | — | — |
| CIFAR-100 residual | — | — |

At the measured ratios, extra evidence was necessary for 24 target counts across the four A panels and 13 across the B panels. No cell and target required it on both panels together. Allowing prices to vary independently produces 90 cases on A and 69 on B, with 18 common cell–target pairs. **None of those 18 had overlapping price intervals.** For example, at 358 correct on CIFAR-10 plain, panel A needs outside evidence for ratios in (1/7, 3/13] and B for (3/13, 1/4]. At exactly 3/13 a tie is sufficient on B.

The [worked case at 400 correct](WITNESS.md) demonstrates why a later miss matters on one panel. Failure to transfer here gives a reason to study panel sensitivity before building a deployment claim.

These are neighboring thresholds on the same paths. Their counts do not estimate a population frequency or give independent replications. Sharing a price and target does not imply sharing a schedule. Cost per detection is a model. There is no new timing test.

## Why the map is exact on these logs

For a fixed target, let P, I and F be the largest validation-to-interval price ratios at which support is optimal under three completions.

1. P gives every row success forever after its first hit.
2. I restores each interior first-hit row’s actual status at the next support time. Other post-hit entries remain successes.
3. F uses all observed outcomes.

Support stops each successful row at the first hit under all three completions. A rival can only do worse as more failures replace successes. Thus P ≤ I ≤ F. Setting unknown post-hit cells to success is simultaneously most favorable to every rival. Positive disclosures alone cannot improve this guarantee. See the [completion argument](../../notes/validation/SEPARATION.md).

For each of 32,768 masks, the cost comparison after multiplying by detection counts is affine in price. At zero price the support schedule wins or ties, since it reaches every possible hit as early as possible. A rival can overturn this only with a negative slope. The smallest nonnegative root among those rivals is the inclusive upper limit, or infinity when none exist. Zero-detection rivals cannot win. See [price intervals](../../notes/validation/BOUNDARY.md). Consequently outside evidence is required precisely on (I, F]. Both panels require it at a common price exactly when the larger I is strictly smaller than the smaller F, provided both have a hit.

The binary tables change only when the target passes an observed count. For successive distinct counts u and w in the union of both panels, all integer targets u < k ≤ w therefore share the same tables. The [machine-readable intervals](regions.jsonl) include inclusive start and end counts, reduced fractions, support schedules in ten-update units, and a tying rival mask for each finite bound. A null panel means no hit. A null limit on a valid panel means infinity. Bit j−1 selects interior check j.

Run the following from the repository root with the [analysis environment](../REPRODUCE.md).

```sh
out="$(mktemp -d)"
PYTHONPATH=crossings:notes/validation python -B crossings/price_map.py --out "$out"
python -B crossings/confirm.py crossings/results/paths.jsonl
python -B crossings/verify_prices.py crossings/results/paths.jsonl "$out/regions.jsonl"
```

The second and third commands use an independent dynamic program. It tracks surviving starts directly and checks price boundaries with integer arithmetic. For a finite bound the verifier checks optimality at zero and the boundary, plus a tying rival that becomes strictly better above it. For an unbounded interval it checks both work and visit count per detection. These arithmetic checks cover the released tables only.
