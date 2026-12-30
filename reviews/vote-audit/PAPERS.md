# What do the two papers prove about stopped voting records?

I read both linked versions in full, including the proofs and experimental appendices. Neither gives a general criterion for estimating a larger fixed-budget plurality score from rows that end because of their own observed votes. That finding is limited to these papers. The basic statistical argument has much older precedents.

Consider an observed record **A, A, stop**. Some complete banks starting with those answers would elect A, and others would elect B. A single such record does not determine its eventual winner. A different question is whether a score computed from the available records has the right expectation under a specified collection rule. Our pilot concerns that second question.

## Sarkar and Baichoo, [Cheap to Draw, Expensive to Trust](https://arxiv.org/abs/2609.40190v1)

| Passage | What it establishes and where it stops |
|---|---|
| [§2, pp. 2–3](https://arxiv.org/pdf/2609.40190v1#page=2) | The framework explicitly permits adaptive question choice, path stopping, grading and audit stopping. Proposition 1 shows how simultaneous bands support subsequent budget selection, including near-optimality and cost-adjusted decisions. Equation 3 separates within-question and between-question uncertainty. |
| [Theorems 4 and 6, pp. 4–6](https://arxiv.org/pdf/2609.40190v1#page=4) and [Theorem 13, p. 11](https://arxiv.org/pdf/2609.40190v1#page=11) | The principal minimax, local allocation and unknown-percentile cost results concern selecting the highest verifier score. The proofs exploit the ordering of those scores. Extending band coverage to plurality does not establish those same optimal costs for plurality. |
| [§6, Lemma 7 and Theorem 9, pp. 7–8](https://arxiv.org/pdf/2609.40190v1#page=7) and [Appendix E, p. 27](https://arxiv.org/pdf/2609.40190v1#page=27) | The paired audit compares binary outcomes on two independent paths for a question. Past rounds set the bets. Simultaneous coverage allows retirement of resolved budgets between pairs. Each new row's required length is set before it is generated. The disagreement here is between path outcomes, unlike our test of equality of the first two answers on one path. |
| [§7.1, p. 10](https://arxiv.org/pdf/2609.40190v1#page=10) and [G.5, p. 31](https://arxiv.org/pdf/2609.40190v1#page=31) | Coverage extends to plurality and pass@k. A path of b independent answers supports subset averaging for k ≤ b. The voting implementation samples subsets and uses a bounded-mean confidence sequence. First success resolves larger pass@k outcomes. An early plurality lead can disappear. |
| [§§7.2–7.4, pp. 10–11](https://arxiv.org/pdf/2609.40190v1#page=10) | Identical answers can reuse grades. An independent panel can be related to a population with an extra sampling bound. Proposition 12 treats within-path dependence given independent complete trajectories from a fixed policy. None supplies a missing suffix of an arbitrary stopped voting log. |
| [Table 3, p. 15](https://arxiv.org/pdf/2609.40190v1#page=15) and [G.3, G.7, pp. 31–32](https://arxiv.org/pdf/2609.40190v1#page=31) | A separate verifier-based comparator uses calibration paths and allows for a later score exceeding a threshold. The MMLU-Pro voting subset runs used full 64-answer rows in every round. Reported answer and grader counts do not resolve our token-matched comparison. |

**Implication.** The paper already supplies simultaneous guarantees for voting and valid early stopping of its audit. It does not say that filtering an archive for rows reaching k preserves the original question distribution or the law of the first k votes.

## Gui, Chen and Shen, [Which Answers Agree?](https://arxiv.org/abs/2610.25752v2)

| Passage | What it establishes and where it stops |
|---|---|
| [§§2–3, pp. 2–3, equations 1–2](https://arxiv.org/pdf/2610.25752v2#page=2) | Adaptive policies appear in related work. The finite-pool target U(n,k) is the average over all k-subsets of n stored responses with 1 ≤ k ≤ n. A realized histogram suffices for that descriptive calculation for any generation history. |
| [§4, Theorems 1–2 and Corollary 1](https://arxiv.org/pdf/2610.25752v2#page=3) and [A.1–A.3](https://arxiv.org/pdf/2610.25752v2#page=11) | Given n and a correct count, the authors derive attainable bounds over allocations of wrong answers, with refinements for category limits and abstentions. The missing information concerns agreement among outputs already collected. No counts are supplied for ungenerated answers. |
| [Theorem 3 and equations 5–6, pp. 4–5](https://arxiv.org/pdf/2610.25752v2#page=4) and [A.4 and B, pp. 12–14](https://arxiv.org/pdf/2610.25752v2#page=12) | For a fixed iid sample with n ≥ k, the subset statistic is unbiased for fresh k-vote accuracy and has variance no higher than a random k-subset. The minimum-variance unbiased refinement assumes a fixed finite alphabet and interior probabilities. The recurrence computes the average exactly. Conditioning on reaching n after observing early agreement or disagreement can violate the iid premise. |
| [§5.1, Proposition 1](https://arxiv.org/pdf/2610.25752v2#page=5) and [A.5](https://arxiv.org/pdf/2610.25752v2#page=13) | Sharp changes across budgets use one shared allocation of wrong answers. Both budgets are bounded by n. |
| [§6, Table 2](https://arxiv.org/pdf/2610.25752v2#page=6), [C](https://arxiv.org/pdf/2610.25752v2#page=14) and [E](https://arxiv.org/pdf/2610.25752v2#page=16) | The 1,403,520 Scorio responses belong to complete pools of 80. The Adaptive-Consistency data used here have 40 generations per question. The authors exclude unusable records, including rows with a single generation. The dataset's name does not imply an evaluation of censored rows. |

**Implication.** An answer-dependent stopping time still leaves an observed pool with a well-defined U(n,k) when k ≤ n. Even then, interpreting it as the performance of fresh k-vote inference requires more assumptions. When k > n the requested subset does not exist.

Both studies use valid-answer voting in the relevant multiple-choice comparisons. Our pilot preserves the earlier pooled invalid category X for consistency. All methods within this comparison use the same treatment. We do not directly compare absolute accuracies across papers.

## What the pilot can actually establish

Here the response-only log records labels in uniformly random order conditional on a bank. Let f(h) be any target on counts h. The rule stops after an agreeing first pair and otherwise finishes all N answers. Define

    pⱼ(h) = hⱼ(hⱼ−1) / [N(N−1)]
    d(h) = 1 − Σⱼ pⱼ(h).

A unanimous bank of category j always presents the record (j,j). Unbiasedness at that bank forces the mean reported score on this record to be f(N eⱼ). Every mixed bank reaches completion with positive probability d. Thus unbiasedness on a mixed bank forces the conditional mean on completion to equal

    [f(h) − Σⱼ pⱼ(h) f(N eⱼ)] / d(h).

Using this very value whenever the bank completes, and the forced score on each stopped pair, attains those means. Averaging out residual randomness and order within each case minimizes variance conditional on every bank among scores unbiased on every bank for this observation rule. The result requires no hidden counts on the stopped branch. If extra features identify different banks from the same pair, or orders cease to be exchangeable, the argument needs reconsideration.

For the plurality credit and U(64,31) targets this reduces to the correction in the [proposal](PROPOSAL.md). The proof is elementary conditioning for one particular rule. The same argument cannot be applied when some mixed banks never reach completion and their scores remain undetermined.

## Why the novelty threshold was missed

[DeGroot (1959), §8, Theorems 8.1–8.3](https://doi.org/10.1214/aoms/1177706361) treats bounded sequential sampling for binary iid observations. For plans with maximum attainable length n, the estimable functions are precisely polynomials of degree at most n. The proof uses a linear expectation map. See the [original pages 97–99](https://scispace.com/pdf/unbiased-sequential-estimation-for-binomial-populations-3exutqf436.pdf#page=18).

For binary iid draws, conditioning on the total correct count in N trials gives the uniformly ordered bank model. The mean of a score is a polynomial in the success probability with Bernstein coefficients equal to the score's conditional means at the N+1 counts. Uniqueness of these coefficients connects the two formulations. A first-repeat rule on binary answers sees at most three draws, so the pilot's obstruction is a special instance of a classical issue. This precedent does not resolve all multicategory or efficiency questions.

The narrower LLM application may still merit study. We did not establish priority, derive a new general cost bound, or show a clear empirical win. Neither branch of the proposed switch criterion is supported.
