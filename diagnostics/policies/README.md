# When should a restart policy pay to look ahead?

A gradient probe costs four update equivalents. Waiting until the next monitor takes five real training updates. An attempt that continues either way would perform those updates anyway. An attempt that would have stopped can still hit the target during the wait. We compare these options on a **development split only**.

## Policies and budget

Use the [image training rules](../../extensions/PROTOCOL.md), including the same monitoring panel and four curvature features. Each start has a first monitored hit $T$ or infinity by 80. Stop immediately on a hit, including ties. Work is the number of training updates actually made plus four per acquired diagnostic. Monitoring, fitting, cheap summaries and prediction are uncharged. All decisions leave the training path unchanged.

Each cell shares a single cutoff $c$ and fitted credit $v$ chosen by [TimeCheap](../../extensions/DECISIONS.md). At a decision time $s$ continue to $c$ exactly when the predicted conditional mean of $Z_s=v1_{T\le c}-(\min(T,c)-s)$ is positive. All forests have 128 trees and seed zero. Sharing $v,c$ isolates signal and decision time but may favor Cheap, which chose both on tuning rows. Paid therefore differs from the separately tuned TimeRich.

| Method | Decision for survivors of update 10 |
|---|---|
| Cheap | Apply TimeCheap directly. |
| Paid | Always pay four and use its rich counterpart with the shared credit and cutoff. |
| Selective | On gated starts use Paid. On all others use Cheap. |
| Wait | On the same gated starts train to 15, keep intervening hits and reconsider survivors. On all others use Cheap. |
| WaitAll | Apply the delayed rule to every survivor. |
| OracleMimic | As Wait, with free access at 15 to the decision Paid would have made at 10. Infeasible benchmark. |

The delayed forest uses the original 24 cheap features and monitoring accuracy at 15. Fit it only on survivors at 15 using the same multi-output success and scaled remaining-work targets for cuts 20 through 80. If $c=15$, stop there. Without training survivors at 15, continue to the shared cutoff. A fallback TimeCheap disables gating and uses its fixed cutoff throughout, with Paid still charged.

### A cheap screen for buying information

Condition on a live prefix $X$ at 10. Write $Z=Z_{10}$. The biggest possible increase in conditional expected net return from any signal at fixed $v,c$ is

$$
V(X)=E[Z_+\mid X]-(E[Z\mid X])_+.
$$

Indeed, for any binary continuation $A$, $AZ\le Z_+$ pointwise. The best action using only $X$ earns the second term and perfect knowledge attains the first. Consequently even a perfect signal cannot repay a fee $h\ge V(X)$ against the optimal cheap action at this credit. This conclusion is conditional on the **true** law. An estimated screen cannot exclude gains from correcting a badly fitted cheap decision.

Compute a plug-in $V$ using consecutive differences of the cheap forest's cumulative hit probabilities and the remaining mass at a miss by $c$. Open the gate only above both $h=4$ and the median plug-in value on tuning survivors. This limits purchases to at most half of tuning survivors, with no hard cap on future cohorts. The gate never uses actual probe values. The median is a design choice. A large value says a signal could help, without predicting how much information curvature supplies.

## What imperfect imitation costs

Let $G$ indicate gated live starts. The following quantities are conditional on $G=1$. Otherwise the methods agree. Set $t=10$, $u=t+d=15$, let $A$ be Paid's continuation decision and $B$ the delayed decision when $T>u$. Write $L=\min(T-t,d)$, $M=\min(T,c)-u$ and $J=1_{T\le c}$. The per-start changes from Selective to Wait are exactly

$$
\Delta C=-h+(1-A)L+1_{T>u}(B-A)M,\qquad
\Delta S=(1-A)1_{T\le u}+1_{T>u}(B-A)J .
$$

The fee disappears on every gated start. Only an immediate abandonment adds initial training work. After $u$, extra work or success depends on the signed disagreement. If $c=u$, set $B=A$ for accounting because no further action is possible. Multiply by $G$ to get unconditional changes.

**Exact imitation.** If $B=A$ on remaining starts, success never falls and the expected work increase is at most $d\Pr(A=0\mid G=1)-h$ per gated start. A nonpositive bound suffices for dominance in expected work per solve for positive solve probabilities. The threshold is sharp given only that abandonment probability. Put all abandoned starts at a miss, and let all continued starts hit later. Work changes by exactly the bound with equal success. At $h=4,d=5$, the crossover is 80% abandoned. With no gated starts the policies coincide.

**Disagreement penalty.** Let $r$ denote Selective's actual expected work per solve, distinct from fitted $v$. Define $F_+$ and $F_-$ on $T>u,c>u$ for wait-only and paid-only continuation, respectively. If the next possible hit after $u$ is at $u+q$, then

$$
\Delta C-r\Delta S\le
-h+(1-A)(L-r1_{T\le u})+(c-u)1_{F_+}+(r-q)_+1_{F_-}.
$$

A wait-only continuation loses at most $c-u$, attained on a miss. A paid-only continuation can lose at most $r-q$ on a hit, attained at the first possible hit, and saves work on a miss. The positive part discards guaranteed benefits. Here $q=5$. Taking expectations and dividing by Wait's **unconditional** solve probability gives an upper bound on its cost-per-solve difference after weighting the gated expectation by $\Pr(G=1)$. This follows by subtracting $r$ times each policy's success from its work. The identity and bound also hold with empirical totals and empirical $r$ when both denominators exist. They supply no sampling guarantee.

## Development comparison

Use all 128 fit starts per cell and tune indices 0–31 to set decisions. Score only tune indices 32–63. This split holds rows out of fitting for this comparison, but the development data were previously used by the project. Estimates are exploratory. No evaluation records enter the script. The values below are charged updates per solve, counting discarded work. Lower is better.

| Dataset, model, optimizer | Gated / 32 | Cheap | Paid | Selective | Wait | WaitAll |
|---|---:|---:|---:|---:|---:|---:|
| Digits, Conv, AdamW | 14 | 89.04 | 93.96 | 91.19 | 89.04 | 89.04 |
| Digits, Conv, SGD | 13 | 69.83 | 74.24 | 71.62 | 70.00 | 70.00 |
| Digits, ResMLP, AdamW | 7 | 68.87 | 73.00 | 69.77 | 68.87 | 68.87 |
| Digits, ResMLP, SGD | 11 | 133.33 | 140.44 | 135.78 | 133.33 | 133.33 |
| Fashion, Conv, AdamW | 11 | 73.15 | 77.89 | 74.78 | 72.86 | 72.86 |
| Fashion, Conv, SGD | 11 | 69.44 | 73.32 | 70.32 | 68.33 | 68.33 |
| Fashion, ResMLP, AdamW | 16 | 108.33 | 111.10 | 108.05 | 105.24 | 105.24 |
| Fashion, ResMLP, SGD | 17 | 64.03 | 68.16 | 66.23 | 64.03 | 64.03 |

Wait cost less per solve than Selective in all eight settings. **WaitAll matched Wait in all eight.** Compared with Cheap, Wait improved three, tied four and worsened one. Selective improved only one. Every cutoff was 80. Across 100 gated starts, Selective abandoned seven. No hit occurred during those waits. Five later decisions differed, gaining three hits and losing none. In Fashion Conv SGD, Wait spent 81 extra updates and gained two hits. A test fixture covers a lost hit and a recovered intervening hit. These small samples cannot establish a general advantage or a latency saving.

[Development totals](development.csv) include the infeasible control. [Paired decomposition](comparisons.csv) reports sums within cell. `delay` is extra work through 15 and `residual` is signed work after 15. `during`, `extra` and `lost` count intervening gains, later gains and later losses. `net` is total work change less empirical Selective cost per solve times hit change. `net_upper` sums the disagreement bound. A blank ratio denotes no solves.

## Reproduction and fresh use

From the repository root with the [pinned dependencies](../../requirements.txt) run

```sh
python -B -m unittest diagnostics.policies.test_policy diagnostics.policies.test_paired
python -B -m diagnostics.policies
```

For one cell, pass ordered, complete Record dictionaries from [training](../../extensions/training.py). Separate fresh starts by seed. The scorer inspects the entire record for validity and replays all controls together. Only the relevant predictor inputs enter each decision. To deploy, call `p.screen(cheap)` on survivors, `p.paid(rich)` only for purchased rows, or `p.waited(later)` only for remaining delayed survivors. Inputs are 2D arrays with 24, 28 and 25 columns respectively. Reconstruct the models from the exact ordered data and pinned code. The specification alone contains no trees.

```python
from diagnostics.policies import fit, evaluate
from diagnostics.policies.policy import comparison

p = fit(fit_rows, tune_rows)
spec = p.spec()
summary, paired = evaluate(p, fresh_rows)
accounting = comparison(paired, p.cutoff)
```

Freeze the cohort, code and comparisons before independent evaluation. Interrupted logs lack the counterfactual futures needed here. The results assume independent restarts within each setting and unperturbed paths. This is an offline update-cost comparison. [Streeter](https://arxiv.org/abs/1902.08285) studies learned restart decisions and [Nan and Saligrama](https://papers.neurips.cc/paper/7058-adaptive-classification-for-prediction-under-a-budget.pdf) study gating costly predictions. Neither learned restarts nor conditional feature acquisition is claimed here as a new idea.

## Independent accounting for a frozen comparison

[The paired audit](paired.py) takes one fitted policy per cell and a dictionary of complete Record lists keyed by `(cell, split)` for both `test` and `shift`. It returns two lists of flat rows for CSV export. It never fits models or loads data.

```python
from diagnostics.policies.paired import tables

actions, summary = tables(policies, data)
```

The audit reconstructs first hits from the monitoring history, compares the checkpoint accuracy features with the monitored prefix, and checks that scoring seeds are distinct across cells and splits and disjoint from training. It recreates the gate, rich and delayed decisions from the fitted forests, independently of the routing function. It compares Cheap against the original TimeCheap evaluator and checks all six methods' actions, charges and solve counts. Both calculations share the fitted trees and frozen thresholds. This checks replay and accounting. It cannot detect every training or modeling error.

- Each action identifies the cell, split, method and start seed. `limit` is the assigned stopping limit and `stop` the realized update. An already observed hit has priority. `gate` marks routing into the method's special action, including every live start for Paid and WaitAll. `bought` alone triggers a fee. `cost` includes the fee.
- Each summary reports one cell, split and method. `spend` includes abandoned work, and `cost` divides this total by solves. `success_rate` uses all starts. `gate_rate` and `buy_rate` use only survivors at 10. `foregone` counts discarded deadline hits. `gained_vs_cheap` and `lost_vs_cheap` compare paired success indicators.
- Percentage differences use 100 times the work-per-solve ratio minus 100. Negative means cheaper. Undefined ratios stay blank. Only Wait rows include the comparison fields with the prefix `wait_`. In particular `wait_wait_only` and `wait_paid_only` count opposite continuation decisions after 15. `wait_during`, `wait_extra` and `wait_lost` record actual changes in successes versus Selective. These summaries are descriptive.
