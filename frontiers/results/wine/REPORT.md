# Can the decision transfer to Wine?

The experiment compares fitting anew with reusing Digits and Fashion residual-MLP policies. Source policies receive raw target features without recalibration. The task target itself comes from a separate Wine pilot. All settings reuse one partition of a small dataset.

## Refit and transfer results

Charged updates per successful restart. A dash denotes no solves. The rate-matched Random column divides expected total work by expected solves. There is no wall-clock or population claim.

| Split | Optimizer | Fit domain | Cheap | Paid | Selective | SelectiveControl | Random | Wait | WaitAll |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| test | sgd | wine | 17.913 | 21.157 | 17.913 | 17.913 | 17.913 | 17.913 | 17.913 |
| test | sgd | digits | 18.268 | 21.512 | 20.142 | 20.142 | 20.142 | 18.268 | 18.268 |
| test | sgd | fashion | 18.268 | 21.512 | 21.512 | 21.512 | 21.512 | 18.268 | 18.268 |
| test | adamw | wine | 20.824 | 23.835 | 20.824 | 20.824 | 20.824 | 20.824 | 20.824 |
| test | adamw | digits | 20.762 | 23.762 | 21.668 | 21.668 | 21.668 | 20.762 | 20.762 |
| test | adamw | fashion | 20.762 | 23.762 | 23.762 | 23.762 | 23.762 | 20.762 | 20.762 |
| shift | sgd | wine | 69.194 | 77.452 | 69.194 | 69.194 | 69.194 | 69.194 | 69.194 |
| shift | sgd | digits | 36.250 | 40.250 | 39.562 | 39.562 | 39.562 | 36.250 | 36.250 |
| shift | sgd | fashion | 36.250 | 40.250 | 40.250 | 40.250 | 40.250 | 36.250 | 36.250 |
| shift | adamw | wine | 28.860 | 32.439 | 28.860 | 28.860 | 28.860 | 28.860 | 28.860 |
| shift | adamw | digits | 26.250 | 29.438 | 28.875 | 28.875 | 28.875 | 26.250 | 26.250 |
| shift | adamw | fashion | 26.250 | 29.438 | 29.438 | 29.438 | 29.438 | 26.250 | 26.250 |

## Lead descriptive contrast

Selective curvature minus waiting on the same gate, in percent of waiting cost, for the two refitted policies on ordinary starts. Positive is more expensive.

- wine_mlp_adamw estimated change +0.000%, paired percentile interval unavailable.
- wine_mlp_sgd estimated change +0.000%, paired percentile interval unavailable.

## Evidence limits

Of 84 matched comparisons, 56 had exactly the same recorded per-attempt costs and solves. 0 had at least one undefined resample. No interval is reported in either case. Other intervals are descriptive paired bootstrap percentiles conditional on trained policies. No multiplicity correction or selection of a winning policy is applied. Disagreement with the earlier image study cannot overturn its fixed test.

[Design](../../PROTOCOL.md) · [All methods](summary.csv) · [Paired contrasts](contrasts.csv) · [Gate decomposition](routing.csv) · [Actions](actions.csv) · [Starts](raw.jsonl)
