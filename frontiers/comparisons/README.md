# Does the gate choose the right starts to measure?

**Development evidence only.** We separate the effects of *what* gets measured, *which* starts are measured, and whether spending the same opportunity on training works better. We reuse the [original policy comparison](../../diagnostics/policies/README.md) and add matched first-order and random controls. We chose these comparisons after seeing the earlier results.

## Design

For each [image setting](../../extensions/PROTOCOL.md), fit on all 128 fit starts. Tune only on indices 0–31 of the tuning split. Score indices 32–63. These 32 rows per setting are separate from fitting here but have already contributed to project development. All cutoffs chosen here were 80. A first monitored hit at or before update 10 counts immediately, bypassing all decisions. A censored miss adds work but contributes no solve.

- **What gets measured.** Paid and Selective acquire two directional curvature estimates using four extra gradient calls. PaidControl and SelectiveControl use four ordinary gradients on consecutive additional training minibatches at unchanged weights. The four control features summarize the mean and sample standard deviation of gradient norms and alignment with the cheap probe. See [the implementation](../../extensions/training.py). Clone the original multi-output forest with its seed and hyperparameters, then fit it on the same survivors with only these four columns exchanged. Share the cheap gate, cutoff, credit, response variables and four-update fee. This differs from independently tuning each variant.
- **Who pays.** Paid and PaidControl buy on every survivor. Selective and SelectiveControl buy only on the same cheap-gated survivors. Others take the Cheap action. Random and RandomControl buy uniformly at the observed gate rate among survivors within the cell. The random arms use analytic expected totals.
- **What waiting buys.** Wait uses that gate to defer the decision from 10 to 15. WaitAll defers every survivor. RandomWait uniformly defers the same fraction as Wait. These policies keep intervening hits and pay for actual updates, with zero acquisition fees. Matching deferral frequency does not equalize total work. OracleMimic remains an infeasible check.

## Results

Charged updates per solve, including failures. Lower is better. Random columns give ratios of expected totals. Control denotes SelectiveControl in this table. [All eleven methods](development.csv) include solves, charges, discarded hits, percentage differences and fee crossings.

| Setting | Cheap | Random | Selective | RandomControl | Control | RandomWait | Wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| Digits Conv AdamW | 89.04 | 91.19 | 91.19 | 91.19 | 91.19 | 89.04 | 89.04 |
| Digits Conv SGD | 69.83 | 71.62 | 71.62 | 71.62 | 71.62 | 69.90 | 70.00 |
| Digits ResMLP AdamW | 68.87 | 69.77 | 69.77 | 69.77 | 69.77 | 68.87 | 68.87 |
| Digits ResMLP SGD | 133.33 | 135.78 | 135.78 | 135.78 | 135.78 | 133.33 | 133.33 |
| Fashion Conv AdamW | 73.15 | 74.78 | 74.78 | 73.89 | 72.19 | 73.05 | 72.86 |
| Fashion Conv SGD | 69.44 | 70.81 | 70.32 | 71.07 | 71.07 | 69.04 | 68.33 |
| Fashion ResMLP AdamW | 108.33 | 109.71 | 108.05 | 112.76 | 114.20 | 106.79 | 105.24 |
| Fashion ResMLP SGD | 64.03 | 66.23 | 66.23 | 66.23 | 66.23 | 64.03 | 64.03 |

Curvature cost less than the first-order control in two settings, tied in five and cost more in one. This pattern held for both universal and selective purchases. Against random acquisition, Selective improved twice and tied six times. SelectiveControl improved once, tied six times and worsened once. Wait improved over RandomWait three times, tied four times and worsened once. WaitAll matched Wait in all eight settings.

Wait cost less than Selective in every setting and less than SelectiveControl in seven. In the exception, Fashion Conv AdamW, both gated probes solved 27 starts. The first-order control spent 70 fewer training updates. Its 1,949 charged updates for 27 solves beat Wait's 2,040 for 28 solves. Raising the fee from four to 5.65 per purchase would erase that advantage with actions held fixed. With curvature free, Selective would beat Wait in two settings, tie in four and still lose in two.

## Exact accounting

For one setting let $B$ be Cheap, $A$ the all-survivor action and $G$ the gate indicator, zero on early hits. All methods use the same unperturbed paths. Write $C$ for charged per-start cost, $S$ for success and $L$ for reaching update 10 without a hit. Let $p=E[G\mid L]$ under the empirical law. For either outcome $Y$, write $\Delta Y=Y_A-Y_B$. It vanishes on early hits. The selected policy realizes $Y_B+G\Delta Y$. Under independent random routing, its counterpart has conditional mean $Y_B+p\Delta Y$ given the full path. This mean also holds for a uniform subset with exactly the routed count.

Compute $R_r=E[C_B+p\Delta C]/E[S_B+p\Delta S]$ and $R_g=E[C_G]/E[S_G]$. Subtracting $R_r$ times successes from costs cancels the random policy's mean residual. When the ratios and conditional covariance exist,

$$
R_g-R_r
=\frac{E[(G-p)(\Delta C-R_r\Delta S)]}{E[S_G]}
=\frac{P(L)\operatorname{Cov}(G,\Delta C-R_r\Delta S\mid L)}{E[S_G]}.
$$

An extra fee identical on all live purchases has zero centered sum. Its effect can still enter through $R_r$ when solve counts differ. [Routing details](routing.csv) give the centered training-work, fee and success **sums**. Divide the work sum by gated-policy solves for `work_term`. Multiply the success sum by $-R_r$ and divide by the same solves for `solve_term`. Their sum is `selected_minus_random`. For Fashion Conv SGD, gating curvature added 1.172 units per solve through training work but recovered 1.660 through more hits, a net decrease of 0.488. The implementation checks these identities with rational arithmetic on the stored actions.

For $b$ purchases, training spend $W$, solves $s$ and comparator cost per solve $R$, the break-even fee is $(sR-W)/b$. Above that price the frozen purchased policy costs more. A negative crossing means even a zero fee loses. Undefined ratios, absent conditional rates and unidentified crossings are blank. With no survivors the random arms exactly reproduce Cheap.

## Reproduction and scope

From the repository root with the [pinned dependencies](../../requirements.txt) run

```sh
PYTHONPATH=extensions:src python -B -m unittest frontiers.comparisons.test_comparisons
PYTHONPATH=extensions:src python -B -m frontiers.comparisons
```

The command reads only [wave-zero development records](../../extensions/results/wave-0/development.jsonl) and writes both CSVs here. To score a separate setting using compatible Record dictionaries, pass one cell at a time.

```python
from frontiers.comparisons import fit, evaluate

bundle = fit(fit_rows, tune_rows, trees=128, seed=0)
summary, routing = evaluate(bundle, scoring_rows)
# Optional, explicitly declared transfer without retraining
transfer_summary, transfer_routing = evaluate(bundle, other_cell_rows, transfer=True)
```

A new cell may have any name but must provide the same feature definitions and order, four control fields on survivors, grid, fee and complete first-hit monitoring records. Transfer adopts the receiving cohort's cell and prespecified target, retaining all source predictors and thresholds. It requires distinct seeds. No transfer result is claimed here.

The observed routing rate is an offline matching statistic. An online policy would have to set its rate beforehand or draw from a known batch. Expected totals can be fractional and their ratio differs from the mean of realized ratios. A tie in aggregate cost need not imply identical decisions. The results use fixed panels and a single split, give no inferential guarantee, and do not establish hardware speedups. Matching four gradient calls does not match optimizer operations, monitoring or latency. Retuning either the cutoff or gate under a new fee could change the comparisons.
