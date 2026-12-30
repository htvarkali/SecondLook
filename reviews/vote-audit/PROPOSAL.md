# Can early stopping preserve the evidence needed to evaluate AI voting?

**Research proposal and reproducible pilot · December 2026**

A lab is deciding whether to sample a reasoning model 1, 4, 8, 16, 32 or 64 times per problem and return the most common answer. Testing every question at the largest budget is expensive. When early answers agree, a lab might stop collecting evidence precisely where additional evidence seems unnecessary. That decision changes which questions get fully observed.

**Research question.** How cheaply can an evaluator identify the least expensive voting budget within one percentage point of the best one, with 95% confidence, when it may stop collecting answers based on the answers it has already seen?

This is an estimation problem on a labeled benchmark. An evaluator can report an accurate benchmark average even if it cannot reconstruct every individual winner. A statistically reliable decision about six budgets is the proposed research goal. The current pilot checks just one component, the average at 64.

## A result we can verify now

Fix one question and an unordered collection of N answers. Imagine revealing those answers in uniformly random order. In a live experiment, exchangeable generations under a frozen protocol justify this conditioning. Independent samples from an unchanged model and prompt are sufficient. Choose a single grading rule before sampling.

- If the first two answers match, stop. Score the repeated answer 1 if correct and 0 otherwise.
- If they differ, collect all N and compute the corrected score below.

Let h be the vector of final answer counts, c the count of the correct answer, and F the fraction of tied plurality winners that are correct. This uses uniform tie-breaking in expectation. The probabilities of two correct answers and two different answers, conditional on h, are respectively

    a = c(c − 1) / [N(N − 1)]
    d = 1 − Σⱼ hⱼ(hⱼ − 1) / [N(N − 1)].

On the disagreement branch use the score S = (F − a)/d. Only this branch needs the full counts. The two agreement outcomes contribute a in expectation, so

    E[score | h] = a + d S = F.

When d is zero the collection is unanimous and the first pair always gives the correct full-vote score. This identity proves zero bias under the stated design. It makes no prediction about which answer will win a particular unfinished vote.

**Why can the score fall outside [0,1]?** Consider a pool with 63 correct votes and one wrong vote. The full vote is correct and there is no agreeing wrong pair, so the correction equals 1. Now allow two wrong votes for the same alternative. The full vote is still correct, but the two wrong answers could appear first. Any rule unbiased for every possible pool must give expected score zero to that stopped pair because it looks identical to the beginning of a unanimously wrong pool. Some other outcome must score above 1 to compensate. The reverse example forces negative scores. Clipping individual scores breaks the argument.

The scores are nonetheless bounded between −1/2 and 3/2. If the correct answer loses or ties, c ≤ N/2 and at least 2c(N−c) ordered pairs differ. This gives the lower bound. For the upper bound, when the correct answer wins or ties, write m for its count and r=N−m. The excess over 1 is at most the number of agreeing wrong pairs divided by the number of differing pairs. When m≥N/2 this ratio is at most r(r−1)/(2mr) for r>0. Otherwise it is at most r(m−1)/(Nr), since no count exceeds m. Both are at most 1/2.

## An impossibility result

Consider a different rule that stops the first time any answer repeats. On binary questions it sees at most three answers. For a bank of N=64 with c correct entries, every terminal record of length at most three has a probability polynomial in c of degree at most three. For example, the probability of a particular ordered pair of correct responses is c(c−1)/(64·63).

Thus the conditional mean of any score based only on that record, with finite expectation and no extra information about the unseen pool, must be a polynomial in c of degree at most three. The target plurality score is zero at c=0 through 31 and one at c=33 through 64. No such polynomial exists. So this rule cannot yield an unbiased estimate for every possible pool. This observation concerns evaluation. A rule can still be useful for answering a user quickly.

These are elementary derivations for this proposal. No claim of priority is made for either result.

## What the pilot found

We used the same 600 SuperGPQA questions at two reasoning settings of gpt-oss-20b, retaining seeds 0–63 among 80 stored generations. This gives 76,800 fixed responses. The source was [Scorio Lite](https://huggingface.co/datasets/harimo/scorio-lite/tree/8a00506b9f016b7136b366f105f137d5947d5093) by Mohsen Hariri. We took shards 0, 6, 12, 18, 24 and 30 per setting. The selection is exploratory and does not represent all fields or model families. Each answer outside the exact uppercase options A–J goes into a common, always-incorrect category X. All resulting single-answer scores match the release's grading flags. This rule lets invalid answers win a vote, so a study must also test other treatments of invalid outputs.

| Random-order calculation | Low | Medium |
|---|---:|---:|
| Full 64-vote accuracy | 42.67% | 49.42% |
| Expected answers observed per question | 29.38 | 24.97 |
| Expected fraction of completion tokens avoided | 42.40% | 47.50% |
| Corrected root mean squared error, percentage points | 0.728 | 0.708 |
| Random completion root mean squared error, percentage points | 1.276 | 1.341 |
| Uncorrected early stop root mean squared error, percentage points | 0.726 | 0.726 |
| Uncorrected early stop bias, percentage points | −0.337 | −0.373 |

**Interpretation.** The correction removes a small systematic underestimate here. The uncorrected shortcut has similar overall error and slightly lower error on low effort. Random completion performs worse at the same expected answer count. A live experiment could have different outcomes. The saved tokens are counterfactual completion tokens only. No new model inference, GPU timing or financial savings were measured.

**Scope of the calculation.** The script integrates over all possible first pairs, assuming independent random permutations across questions. Root mean squared error measures the error of the 600-question mean relative to the fixed full-bank score, due solely to which answers are revealed. It excludes uncertainty from generating new banks, drawing new questions and incorrect references. The full-bank score is exact for these pools. These numbers do not establish a confidence guarantee for future generations.

For the uncorrected shortcut the disagreement score is simply F. For the random baseline, finish independently with probability u equal to the average disagreement frequency of this bank. Return the mean accuracy of the first two if unfinished. If finished, return p+(F−p)/u, where p=c/N. This comparator is unbiased and has the same expected number of answers. It gets the mean completion rate from the reference data for this matched comparison. It need not consume the same number of tokens. The code counts skipped tokens using the exact probability that the first pair matches and excludes the specific response whose tokens are being counted.

## What would make this a substantial paper?

1. **Characterize when the target can be recovered.** For a fixed collection rule let A[o,h] be the probability of observing stopped record o given final counts h. An unbiased score vector w for a target f exists exactly when Aᵀw=f. This is basic linear algebra. The hard part is finding a usable criterion and efficient algorithms when the possible answers and stopping histories are too numerous to enumerate. Find lower bounds on unavoidable estimation error for rules that discard too much information.
2. **Learn a data collection rule.** On separate development questions, learn when to stop, continue briefly or complete the bank. Use only available prefix features, such as agreement, vote margin and token lengths. Jointly choose the stopping rule and correction weights to minimize expected tokens for a fixed variance target. If a rule uses lengths, the hidden state must include answer–length pairs. Check exact small cases by enumerating the stopping tree, then compare an approximation to the optimal cost. Freeze before evaluation.
3. **Certify the choice after examining multiple budgets.** For each k, define the target on a completed pool as the mean vote credit over all size-k subsets. The same correction works because all targets agree on a unanimous pool. Derive joint error bounds for differences between budgets, then pick the cheapest one within a prespecified tolerance. Report an unresolved decision when the data are insufficient. Distinguish guarantees for a randomly ordered bank from guarantees for fresh responses under exchangeability. A simultaneous 95% band with one-point tolerance is an ambitious target and may need many more than 600 questions.
4. **Try to break it.** Test on unseen model families and question domains. Reserve all pilot questions for development. Compare against random completion with control variates, mandatory random audits of some agreeing pairs, naive agreement stopping, exact early locking, and full-pool paired and subset audits. Compare at matched coverage and error, charging all completion tokens, prompt costs and overhead. Check for correlated generations, label noise, missing outputs, order effects, rare wrong consensus and changing decoders. New prompts conditioned on earlier answers require a different statistical model.

**Decision rule for continuing.** Predeclare a practical advantage, for example at least 20% fewer generated tokens than the strongest valid alternative at matched precision and coverage on two held-out model families. Treat that value as a research decision, not a venue requirement. If the rule fails, drop the efficiency claim. If careful literature review also finds the general theory already established, pivot before writing a full paper.

## Closest work to challenge the proposal

- [Feng et al., ICML 2026](https://proceedings.mlr.press/v306/feng26a.html) optimize how to allocate samples to answer questions. Our target is estimating the performance of a specified full-budget rule after selective collection.
- [Zrnic and Candès, ICML 2024](https://proceedings.mlr.press/v235/zrnic24a.html) study statistical inference with selective acquisition. This is a strong basis for positive-probability randomized audit baselines.
- [Liu, 2026 preprint](https://arxiv.org/abs/2605.03379) bounds binary vote accuracy from two calls per example. Our design deliberately finishes some questions.
- [Gui, Chen and Shen, 2026 preprint](https://arxiv.org/abs/2610.25752) study missing agreement information and exact subset averaging from available counts. Here the amount of data collected depends on the observed answers.
- [Sarkar and Baichoo, 2026 preprint, section 7.1](https://arxiv.org/pdf/2609.40190#page=10) already address simultaneous curve certification, including voting. The proposed contribution needs a cost or theory advantage over these audits.
- [Li and Li, 2026 preprint](https://arxiv.org/abs/2610.01014) describe exact early locking. It preserves every full-budget output and is essential as a comparison.
- [Alon et al.](https://arxiv.org/abs/2612.08857) investigate stopping when an answer repeats. The binary counterexample above concerns using such logs to evaluate a different rule.
- [Li and Long, NeurIPS 2026](https://arxiv.org/abs/2611.21241) address selection across test-time strategies. Merely adding a multiple-comparison adjustment is insufficient novelty.

The most defensible open target is to jointly design selective within-question collection and statistically valid budget comparison, including rules that never finish some prefixes. A targeted literature review cannot establish that no prior result exists.

## Reproduce or review

Run `python3 audit.py` and `python3 -B -m unittest -v` inside the extracted folder. No downloads or external Python packages are needed for these checks. The tests enumerate all 360 three-label count vectors for N=2 through 11, checking every possible ordered first pair and accounting for unequal response lengths.

The included `histograms.csv` contains derived counts and total completion lengths per answer type. Each of the 600 anonymized question indices is shared across the two settings. The dataset license is provided in `SCORIO-LICENSE.txt`. To regenerate the table from the public release use Python 3.10+, curl and DuckDB (tested with 1.5.6). Run `python3 prepare.py` to download the selected shards and rebuild the table. No questions or model-generated text appear in the derived file.
