# Adaptive read selection on fixed paths

Conditional expectations in image equivalents over previously measured paths. These are neither observed clock savings nor new training runs.

## noisy100

18 development checks and 110 control checks on 36 starts.

| Read cost | Miss cost | Full | One | Pair | Best fixed on development | Adaptive | Margin over strongest control |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 6000 | 0.000 | 64085.513 | 73719.787 | 49583.439 | 73276.320 | -443.467 |
| 0 | 6000 | 0.000 | 82943.406 | 102264.118 | 129453.276 | 129453.276 | 0.000 |
| 125 | 6000 | 0.000 | 73514.460 | 87991.953 | 71255.407 | 94131.604 | 6139.651 |
| 500 | 6000 | 0.000 | 45227.619 | 45175.455 | 22798.210 | 41226.036 | -4001.583 |
| 250 | 250 | 0.000 | 64477.620 | 74209.563 | 49744.578 | 73536.336 | -673.227 |
| 250 | 12000 | 0.000 | 63676.358 | 73208.715 | 49415.295 | 72961.986 | -246.730 |

## tiny200

37 development checks and 220 control checks on 36 starts.

| Read cost | Miss cost | Full | One | Pair | Best fixed on development | Adaptive | Margin over strongest control |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 6000 | 0.000 | 219743.069 | 245944.219 | 195848.504 | 253627.491 | 7683.272 |
| 0 | 6000 | 0.000 | 248919.661 | 293234.342 | 375603.421 | 375603.421 | 0.000 |
| 125 | 6000 | 0.000 | 234331.365 | 269589.280 | 249830.288 | 300957.706 | 31368.426 |
| 500 | 6000 | 0.000 | 190566.478 | 198654.096 | 129223.519 | 180766.657 | -17887.439 |
| 250 | 250 | 0.000 | 220178.802 | 246492.468 | 196086.194 | 254011.913 | 7519.445 |
| 250 | 12000 | 0.000 | 219288.391 | 245372.133 | 195600.480 | 253231.786 | 7859.654 |

**Joint modeled improvement — fail.**

Only the first row per task determines the decision. The other prices measure sensitivity. The calculation omits actual recovery paths, device-specific batch effects, reorder time and policy implementation costs. See [the design](../../../syncstudy/ADAPTIVE.md).
