# Should the voting study replace the curvature paper?

**Keep the curvature paper.** At the same expected token cost, giving every question the same number of answers has lower root mean squared error (RMSE) than our correction at both reasoning settings. The correction removes bias, which could matter in a larger study. It does not give the clear accuracy advantage required here.

[Original proposal and proofs](PROPOSAL.md) · [Full-paper review](PAPERS.md) · [All results](comparison.csv) · [Calculation](compare.py) · [Subset algorithm](subsets.py)

## What changed the decision

The original pilot matched the **number of answers** to a randomized completion baseline. The questions that consume all 64 answers tend to have longer outputs. At low effort, our rule uses 29.38 answers per question on average, yet the same expected completion tokens buy 36.87 uniformly allocated answers. At medium effort the corresponding numbers are 24.97 and 33.60. That is enough to change the comparison.

These are the same 600 SuperGPQA questions at low and medium reasoning effort for gpt-oss-20b, with 64 stored outputs per question per setting. The reference is the mean tie-adjusted accuracy of the full 64-answer vote, **42.67%** and **49.42%** respectively. Each cell below is in **percentage points, low / medium**. Negative bias means the method underestimates the reference.

| Method scored against the 64-vote reference | Bias | Fixed-panel RMSE | RMSE with question sampling |
|---|---:|---:|---:|
| Stop on agreement, corrected | 0 / 0 | 0.728 / 0.708 | 2.143 / 2.156 |
| Stop on agreement, uncorrected | −0.337 / −0.373 | 0.726 / 0.726 | 2.043 / 2.071 |
| Equal draws per question | +0.297 / +0.270 | 0.624 / 0.543 | 2.030 / 2.050 |
| Average of all 31-subsets of equal draws, a shorter-vote proxy | +0.338 / +0.268 | 0.538 / 0.487 | 1.991 / 2.030 |
| Random completion with a 16-subset correction | 0 / 0 | 0.811 / 0.748 | 2.173 / 2.169 |
| Random completion with a 31-subset correction | 0 / 0 | 1.036 / 1.130 | 2.267 / 2.329 |
| All 64 votes on randomly selected questions | 0 / 0 | 1.731 / 1.938 | 2.656 / 2.810 |

The correction beats the three unbiased 64-vote controls shown here. It trades slightly higher fixed-panel error at low effort for slightly lower error at medium effort compared with the uncorrected rule. It loses to equal draws on both panels. Bias can persist as more questions are added, so this is a decision about the 600-question experiment.

## What an all-subsets comparison can measure

For an observed prefix of length n, U(n,k) averages the vote credit over every subset of k distinct observed answers. **U(2,64) is undefined.** U(64,64) contains just the full vote. Falling back to the two-answer vote when stopped and using U(64,64) otherwise recovers the uncorrected row exactly. Dropping all short rows would selectively remove questions where answers agree.

We used three additional checks to avoid treating an unavailable vote as observed.

1. For every equal-length prefix, average **all** subsets of 31 answers. We chose 31 as the largest odd number strictly below the smallest matched prefix size across both cost conventions. It is a proxy for the 64-vote target and its bias is charged in the table.
2. For a direct, unbiased comparison, change the target for both methods to U(64,31). The corrected rule uses this quantity in place of the full vote on disagreements. On the same expected completion budget, the results are below.
3. For unbiased estimates of the original 64-vote target, we also sampled full questions at random and tested two randomized completion designs that use all subsets on completed questions.

| Method for the common 31-vote target | Bias | Fixed-panel RMSE | RMSE with question sampling |
|---|---:|---:|---:|
| Corrected early stop | 0 / 0 | 0.643 / 0.640 | 2.022 / 2.072 |
| All 31-subsets of equal draws | 0 / 0 | 0.419 / 0.406 | 1.962 / 2.012 |

## Cost and uncertainty

| Cost convention | Expected tokens for each matched design, low / medium | Equal answers per question in expectation, low / medium | Equal-draw fixed RMSE, low / medium |
|---|---:|---:|---:|
| Completion only | 8,295,665 / 36,427,828 | 36.866 / 33.598 | 0.624 / 0.543 |
| Prompt plus completion | 14,106,379 / 41,091,261 | 34.312 / 32.347 | 0.650 / 0.552 |

The comparison matches total tokens **in expectation**, with a separate match for each setting. Individual replays vary in length. We use the original completion-token accounting first, then charge the prompt on each draw without a cache discount. No model was called. These are counterfactual token costs, with no inference-time or dollar measurements.

For a fixed bank, reveal its 64 physical answers in a uniform random order independently across questions. The adaptive rule stops when the first two match and otherwise collects all 64. For a response in category j with count hⱼ, its probability of being skipped is

    [Σᵢ hᵢ(hᵢ−1) − 2(hⱼ−1)] / (64 × 63).

Multiply by token totals in each category to account for response length. Let T be the resulting expected panel cost and B the cost of observing everything. For equal draws set t = 64 T/B. Draw one integer for the entire panel, either floor(t) or ceil(t), with upper probability equal to the fractional part of t. Each question gets exactly that many answers in the replay. This preserves the expected cost by symmetry. The CSV includes each neighboring integer separately, labeled `fixed_n`. Even the cheaper integer beats the correction in all four comparisons.

For randomized completion take m = 16 or 31 and finish each row independently with probability u = (t−m)/(64−m). An unfinished row gets its m-vote credit. On completion return U(64,m) + [F − U(64,m)]/u, with F the 64-vote credit. Its expectation is F. For random full questions, choose a simple random sample without replacement of size 600 T/B, rounded by the same lottery. Use the selected mean with the finite population variance correction.

For each fixed allocation let μᵢ and vᵢ be the mean and variance of the reported credit for question i, and Fᵢ its target. With Q = 600,

    bias = mean(μᵢ − Fᵢ)
    fixed MSE = bias² + Σᵢ vᵢ / Q²
    total MSE = fixed MSE + Var_empirical(μᵢ) / Q.

The latter calculation treats 600 newly sampled question banks as independent draws with replacement from the observed panel. It targets the original panel's average and keeps the allocation rule calibrated to it. The empirical variance uses divisor Q. It uses each method's mean because biased methods can also change between-question variation. For a shared rounding coin we mix the two conditional MSEs before taking square roots. For a subsample of r full questions the fixed MSE is (1/r − 1/Q) times the sample variance of F, and the total MSE is Var_empirical(F)/r.

This sampling model is a sensitivity analysis. The six shards per setting were selected for exploration. The calculation cannot account for new model generations, shifted domains, correlated questions or grading errors. The full 64-vote reference alone has question-sampling RMSE of 2.016 / 2.036 points under this model. The figures describe typical error. A coverage guarantee would require a separate analysis.

## Reproduce offline

Run inside this folder with Python 3.10 or newer. All calculations below use the standard library.

```sh
python3 -B audit.py
python3 -B compare.py
python3 -B -m unittest -v
```

The pilot script reproduces the original answer-count comparison. The new script regenerates [comparison.csv](comparison.csv) analytically, including the second moment of the subset average. It counts all prefix histograms, combines equivalent permutations of wrong categories with their physical multiplicities, then computes the subset credit within each prefix. The mean must agree with direct uniform sampling of 31 answers from 64. Tests also compare both moments to enumeration of physical subsets.

[Scorio Lite](https://huggingface.co/datasets/harimo/scorio-lite) by Mohsen Hariri supplies the scores and lengths. See the [source license](SCORIO-LICENSE.txt). The pilot uses shards 0, 6, 12, 18, 24 and 30 for both settings and seeds 0–63 from each question. As in the original pilot, all outputs outside exact uppercase A–J share a single incorrect voting category X. X can win or tie. Correct ties receive their fractional share. The released files contain anonymized counts and token totals only.

For an optional rebuild from the pinned revision, install DuckDB (tested with 1.5.6) and curl. Use the same empty cache for both commands. Keep the downloaded Parquet files outside the repository.

```sh
cache=$(mktemp -d)
python3 -B prepare.py --cache "$cache"
python3 -B prompt_costs.py --cache "$cache"
python3 -B compare.py
python3 -B -m unittest -v
```

## Review request for Claude

Check the exchangeability assumption and the score on the disagreement branch in [the proposal](PROPOSAL.md). Check the two different meanings of incomplete logs in [the literature review](PAPERS.md). Finally, check the shared rounding coin, the per-method question variance and the distinction between U(n,31) and the 64-vote target. The proposal is archived for scrutiny. No change to the curvature study is proposed.
