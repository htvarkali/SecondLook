# Predicting whether another update is worth its cost

This is a prospective comparison for [the extension study](PLAN.md). The implementation in [decisions.py](decisions.py) takes three disjoint cohorts of independent attempts. Each row contains the first hit time $T$ and features available by a single checkpoint $t$. A hit at the deadline $D$ counts as success. Represent a miss by $+\infty$ or an integer above $D$. Candidate cutoffs are a fixed finite list satisfying $t<c\le D$.

## Six policies and a matched-price control

| Method | Signal at the checkpoint | Decision | Additional price |
|---|---|---|---:|
| Fixed | None | Always continue to a tuned cutoff | 0 |
| Progress | Monitoring accuracy at $t$ | Restart only if accuracy falls strictly below a tuned threshold | 0 |
| MissCheap | Cheap features | Restart if predicted deadline miss probability reaches the tuned threshold | 0 |
| MissRich | Cheap features plus curvature | Same threshold rule with its own fitted model | $h$ |
| TimeCheap | Cheap features | Continue if predicted benefit exceeds zero at the chosen cutoff | 0 |
| TimeRich | Cheap features plus curvature | Same benefit rule with its own fitted model | $h$ |
| TimeControl | Cheap features plus a first-order probe | Apply the TimeRich procedure in a separate fit with the same extra price | $h$ |

The first six rules come from one call to `fit`. For TimeControl the runner supplies a second fit whose rich features replace curvature with an equal number of first-order features. The price in the image comparison is four additional gradient evaluations for either probe.

Every policy uses one global cutoff chosen before an attempt. All hits through $t$ take priority and incur no diagnostic charge. For each paid rule, each surviving attempt incurs $h\ge1$ once, including a warning, a threshold that never warns or a fallback. The probe cannot change the trajectory. Because its price is already paid when a decision is made, it enters the tuning objective and measured spend, without being subtracted again from the benefit.

### Estimate on fit rows

For each candidate cutoff, the fixed rule spends $\min(T,c)$ and succeeds if $T\le c$. Compute a common reference value on the **fit cohort only**.

$$
r=\min_c \frac{\sum_i\min(T_i,c)}{\sum_i\mathbf{1}\{T_i\le c\}}.
$$

Omit cutoffs with no solves. The reference is an empirical fixed-policy cost per success. It is computed separately from the fitted predictions and uses the same fit rows as the forests. Neither tuning decisions nor evaluation outcomes enter it. It approximates the value of restarting with a fixed policy. It need not equal the optimal cost per solution for a learned rule.

Fit classifiers and regressors only on survivors $T>t$. For a feature vector $x$ and each cutoff, the regression estimates

$$
p_c(x)=P(T\le c\mid x,T>t),\qquad
w_c(x)=E[\min(T,c)-t\mid x,T>t].
$$

One multi-output regression forest per feature set learns all binary success indicators and capped work divided by $c-t$. Both types of targets then lie in $[0,1]$. Multiply the predicted fractions by $c-t$ to restore update units. Shared leaves give every cutoff the same mixture of training rows. The decision continues when $a r\hat p_c(x)-\hat w_c(x)>0$, where $a$ is a positive tuning multiplier. An exact tie restarts. The two classifier controls estimate $P(T>D\mid x,T>t)$ and use an observed constant for one-class samples.

**What the work output contributes.** On the complete monitoring grid $c_j=t+5j$, define $p_0=0$ among survivors. For $k\ge1$,

$$
w_{c_k}(x)=5\sum_{j=0}^{k-1}(1-p_{c_j}(x)).
$$

For one start, each interval costs five updates exactly when the start has survived through its left endpoint. Taking expectations gives the formula. The joint forest averages both target types with the same weights, so the identity also holds for its predictions after undoing the work normalization. The work target adds no independent label information beyond the full success curve. It can affect which splits the joint loss selects. A single deadline probability generally cannot reconstruct that curve. This identity requires the full monitoring grid and first hits on that grid.

Each forest uses the same integer seed, 256 trees by default, minimum leaf size 5, square-root feature sampling, one worker and other scikit-learn defaults. A caller can change the tree count and seed before development. Preserve the code, dependencies, fit rows and order as well as the choices when freezing.

### Select on tune rows

Minimize total spend divided by total successes over the entire tuning cohort, including hits through $t$. Search the following candidates in order. For each candidate try all sorted unique cutoffs. On equal cost per solve retain the earlier candidate, then the shorter cutoff.

* **Fixed** searches just the cutoffs.
* **Progress** tries threshold zero first, then every distinct positive monitoring accuracy among tuning survivors in ascending order. A tie continues. The implementation reads zero-based column 11 from the cheap matrix when it has at least 15 columns. Short synthetic matrices and a single live accuracy use column zero.
* **Miss** tries the 40 linearly interpolated empirical quantiles from 0.20 through 0.98 of tuning survivor scores in ascending order, then threshold 2 to suppress warnings.
* **Time** tries multipliers $a$ of 0.5, 0.75, 1, 1.25, 1.5, 2 and 3, separately for each feature set. The selected multiplier is stored with the cutoff. The estimate $r$ itself stays fixed.

Ignore zero-solve candidates. Fixed defaults to the largest offered cutoff if none solve. A rule uses the tuned fixed cutoff without warnings when no tuning starts reach the decision or no candidate solves. Miss and Time also fall back if no fit starts survive. Time falls back if $r$ is undefined. Choices record the fallback flag. The procedure never refits a predictor on tuning rows.

### Evaluate once on unused rows

An attempt spends its actual updates through success, warning or cutoff plus any paid surcharge. Cost per solve is the ratio of summed spend to the number of solves. The `measured` flag records purchases of the extra diagnostic. Neither prediction latency nor additional system overhead enters this accounting. The separate timing study can call `predict_one(method, cheap, rich=None)` on a single survivor with two-dimensional inputs to time just one policy. Even in fallback, count the mandatory feature acquisition for rich methods.

[Timing](timing.py) calls the training attempt on an MPS device. Its synchronized region starts before model initialization and ends after stopping. The same timed seed is used by each method. A distinct warm-up seed per method uses an unreachable target to exercise the checkpoint. Warm-up and initial dataset loading are excluded. Order is randomized in Latin-square blocks of six methods or seven when `control_policy` is supplied. Every method occupies each position once per complete block. The logs preserve warnings, early solves, accepted continuations and shared accuracy-prefix mismatches. The wall-time ratio includes every timed attempt, including abandoned work. The two price models can give different rankings.

A paired comparison reports $100(C_{\rm method}/C_{\rm reference}-1)$ for costs per solve. It resamples attempt indices jointly, with replacement, and recomputes each ratio from totals. Defaults are 5,000 replicates and a two-sided 99.5% percentile interval. Set the error level for the planned comparison family before evaluation and reuse a bootstrap seed for contrasts on the same starts. These intervals condition on the fitted rules and sampled setting. They exclude uncertainty from fitting, target selection and device timing. A point ratio is undefined with zero solves in either rule or zero reference cost. If any bootstrap ratio is undefined the interval is withheld. Missing results are Python `None`, with the number of valid replicates recorded.

## Interface and checks

Each cohort is `(hit, cheap, rich)` with shapes `(n,)`, `(n,a)`, and `(n,b)`. Supply the complete augmented features as `rich`. The caller is responsible for split isolation, row alignment and using only prefix information. Values for earlier solves may be missing because fitting, tuning and evaluation skip those features.

```python
from decisions import fit, paired, summarize

model = fit(fit_rows, tune_rows, t=t, deadline=D, cutoffs=cuts, h=h, seed=fit_seed)
choices = model.spec()  # JSON-safe choices, not serialized trees
# After the development review and freeze
outcomes = model.evaluate(test_rows)
rows = summarize(outcomes)
contrast = paired(outcomes, "TimeRich", "TimeCheap", seed=bootstrap_seed, alpha=alpha)
```

For survivors alone, `model.predict(cheap, rich)` returns absolute stop vectors. A stop of $t$ requests immediate restart. In evaluated records, `planned` stores that choice or the prior hit for an already solved row, and `stop` counts actual updates. Run the [synthetic tests](test_decisions.py) from the repository root.

```sh
PYTHONPATH=extensions python3 -B -m unittest extensions/test_decisions.py extensions/test_timing.py -v
```
