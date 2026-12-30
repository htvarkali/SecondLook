# Can an early training diagnostic repay its cost?

**Prior-art audit for independent review.** The question is whether paired records can rule out a useful saving before we build a predictor, and whether a real measurement beats spending comparable compute on training. The [earlier image records](../extensions/results/wave-0/REPORT.md) are retrospective here. This targeted full-text search cannot establish priority.

## What is already known

[Streeter, Theorem 1](https://arxiv.org/pdf/1902.08285#page=3) optimizes success per expected cost for repeated independent starts. [Equation 2 and Lemma 4](https://arxiv.org/pdf/1902.08285#page=5) give the corresponding net-reward test. [Gergatsouli and Tzamos, Eq. 3](https://papers.nips.cc/paper_files/paper/2023/file/29d319f7c1513c9ecd81d3a6e9632a6e-Paper-Conference.pdf#page=5) already give the finite-sample reservation formula. Set the opening cost to average work through the checkpoint including survivor fees. Assign each early hit value zero, each later hit its residual delay and each miss an arbitrarily large penalty. With at least one hit, minimizing over retained scenarios recovers the same oracle cost per hit. This numerical equivalence leaves the training assumptions to justify.

## Five claims to challenge

### 1. Can a feasible saving be excluded?

At a fixed candidate reference ratio, betting on linear combinations of paired scores fits [Arnold, Masini and Ziegel, §2.3, Eq. 7](https://arxiv.org/pdf/2612.14533#page=7). Even the six-of-eight aggregation has an exact precedent. Drop the largest two e-values and average the rest, as in [Vovk and Wang, §6, Algorithm 1](https://arxiv.org/pdf/1912.13292#page=18) with all eight hypotheses and [Alnaji, §7.4, Eq. 20](https://www.mdpi.com/2227-7390/14/21/3933#:~:text=Lower%20Trimmed%20Means) with λ = 1 and m = 6. Rejection addresses a count, without identifying which settings fail.

**Review target.** Check the [paired calculation](inference/certify.py) over the entire unknown-ratio interval, including unseen logical outcomes. Take endpoint minima inside each mixture component. Challenge power against separate bounds and a full-alphabet method such as [Shekhar, Eq. 3](https://arxiv.org/pdf/2512.20039#page=6). That likelihood comparison requires a certified upper bound on the null maximum. A fitted feasible point can give an unsafe denominator. Report abstention and false exclusion near ties and rare hits.

### 2. When should we measure?

[Hansen and Zilberstein, §3.4, Definition 9 and Theorem 3](https://www.cs.cmu.edu/~eugene/refs/f-thesis/Hansen-zilberstein-01.pdf#page=10) jointly optimize additional compute and paid monitoring under Markov quality dynamics. The [checkpoint calculation](timing/__init__.py) separates extra work from fees avoided on intervening hits. Freeze the allowed times. An exclusion over a menu of common checkpoints leaves open choosing time separately for each start.

### 3. Is another block of training worth more?

[Wu et al., §§2.6–2.7](https://proceedings.mlr.press/v115/wu20a/wu20a.pdf#page=6) charge the incremental cost of extending a run and allow derivatives. [Vu et al., §§3.1–3.2](https://arxiv.org/pdf/2611.02722#page=6) distinguish information-only stages from collectable results and decompose losses against an optimal staged search policy. Our [paired comparison](policies/README.md#what-imperfect-imitation-costs) concerns immediate purchase versus continuing the same path toward a first hit. Preserve intervening hits, separately count both directions of later disagreement and verify the path is unchanged. Exact imitation is an infeasible control. Require an implementable delayed rule and synchronized timing.

### 4. Which starts should pay?

[Nan and Saligrama, §3](https://proceedings.neurips.cc/paper_files/paper/2017/file/d9ff90f4000eacd3a6c9cb27f78994cf-Paper.pdf#page=3) gate costly predictions. [Krale et al., §3.1, Eq. 6](https://arxiv.org/pdf/2303.08271#page=4) value measurement via the expected improvement in the next action less its fee. [Jain and Vedam, §§4.1–4.3](https://arxiv.org/pdf/2610.36544#page=9) already derive a restart ceiling, price richer information and certify decisions under a residual budget. Our [gate](policies/README.md#a-cheap-screen-for-buying-information) estimates room for perfect information. Actual curvature may convey none of it. Compare with never buying, always buying, random purchase at matched coverage, waiting on all starts and a matched first-order probe. The mandatory-fee exclusion cannot reject selective purchasing.

### 5. Does the result transfer?

[Streeter, §4](https://arxiv.org/pdf/1902.08285#page=6) already evaluates training curves on CIFAR-10 and ImageNet with varying hyperparameters. Our [DeepOBS audit](validation/README.md) leaves nine candidate matched seeds per setting and no paired probes. [Schürholt et al., Table 1 and §3.3](https://papers.nips.cc/paper/2022/file/f94d5edb5c01715d879693ddbfdc1b98-Paper-Datasets_and_Benchmarks.pdf#page=4) describe much larger seed collections with epoch validation metrics. Their [release inventory](https://github.com/ModelZoos/ModelZooDataset#model-zoos) lists bundled archives. Coverage of usable traces there remains unverified. Establish independence, missingness and denominator support before replay. Charge trace collection and fitting against future uses. External curves alone cannot identify the price or benefit of an unrecorded probe.

The Arnold, Shekhar, Vu and Jain manuscripts are cited as preprints. No fresh confirmatory outcomes enter this comparison.
