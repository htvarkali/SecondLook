# Can buying a diagnostic at update 10 repay its cost?

The primary global e-value, conservatively rounded down in the integer calculation, is approximately **146.96546**. The fixed threshold is 20. **Reject the six-setting feasibility claim.**

The claim concerns at least 15% lower population work per solve in at least six of eight settings versus frozen Cheap, with every survivor paying four update equivalents even for perfect information. It excludes optional acquisition, later decisions, elapsed time and new tasks. This is one test conditional on the original development data.

## Descriptive reference comparisons

Charged work divided by solves. A dash indicates no solves. OracleMimic requires unavailable information. Read summary.csv for paired losses, purchases, gate coverage, decision disagreements and secondary accuracy conditional on a solve.

| Split | Setting | Cheap | Paid | Selective | Wait | WaitAll | OracleMimic |
|---|---|---:|---:|---:|---:|---:|---:|
| test | digits_conv_adamw | 98.927 | 104.288 | 102.068 | 98.953 | 98.953 | 98.953 |
| test | digits_conv_sgd | 76.967 | 79.891 | 77.163 | 77.919 | 77.919 | 75.740 |
| test | digits_resmlp_adamw | 66.768 | 70.846 | 67.866 | 66.700 | 66.700 | 66.700 |
| test | digits_resmlp_sgd | 136.986 | 144.177 | 140.206 | 135.944 | 135.944 | 136.986 |
| test | fashion_conv_adamw | 76.237 | 80.958 | 78.583 | 75.172 | 75.172 | 76.510 |
| test | fashion_conv_sgd | 67.522 | 71.934 | 68.727 | 67.335 | 67.335 | 67.841 |
| test | fashion_resmlp_adamw | 122.358 | 128.039 | 123.852 | 123.657 | 124.179 | 121.523 |
| test | fashion_resmlp_sgd | 69.849 | 74.263 | 71.987 | 69.849 | 69.849 | 69.849 |
| shift | digits_conv_adamw | 1021.000 | 1072.200 | 1072.200 | 1021.000 | 1021.000 | 1021.000 |
| shift | digits_conv_sgd | – | – | – | – | – | – |
| shift | digits_resmlp_adamw | 725.714 | 762.286 | 762.286 | 725.714 | 725.714 | 725.714 |
| shift | digits_resmlp_sgd | – | – | – | – | – | – |
| shift | fashion_conv_adamw | 505.000 | 456.500 | 456.500 | 364.500 | 364.500 | 453.750 |
| shift | fashion_conv_sgd | – | – | – | – | – | – |
| shift | fashion_resmlp_adamw | 263.684 | 277.158 | 264.105 | 263.684 | 263.684 | 263.684 |
| shift | fashion_resmlp_sgd | 95.729 | 101.062 | 101.062 | 95.729 | 95.729 | 95.729 |

Each setting uses 256 reference starts and 64 separate starts with half-scale initial weights and biases. The shift is descriptive. Each start is shared across methods. The eight settings reuse two datasets. These comparisons carry no separate significance claims.

[Design](../../PROTOCOL.md) · [Exact numerators and denominators](scores.csv) · [All policies](summary.csv) · [Matched actions](actions.csv) · [Raw starts](raw.jsonl)
