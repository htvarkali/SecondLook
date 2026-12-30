# Can a training signal tell us when validation is worth its cost?

**Research challenge.** On a fixed training trajectory, does choosing checks from information already available during training reduce elapsed time per detected success beyond a strong schedule chosen in advance? The difficult case is a target reached briefly and then lost. An unobserved success cannot stop a deployed run.

## What a contribution must add

- [Finkelstein and Markovitch, §3](https://csaws.cs.technion.ac.il/~shaulm/papers/pdf/Finkelstein-Markovitch-aij2001.pdf#page=6) already optimize schedules for costly goal checks. Their monotone goal persists after first attainment. Neural validation accuracy can fall back below target. [Hansen and Zilberstein, §3.4, Theorem 3](https://www.cs.cmu.edu/~eugene/refs/f-thesis/Hansen-zilberstein-01.pdf#page=10) already optimize when to monitor and stop under Markov quality dynamics. Choosing the next check adaptively is established work.
- [Mahsereci et al.](https://arxiv.org/pdf/1703.09580#page=1) use gradient statistics for early stopping without a validation set. Here minibatch signals can trigger a check. Only a measured success on the full progress panel qualifies. [Wu et al., §§2.1 and 2.6](https://proceedings.mlr.press/v115/wu20a/wu20a.pdf#page=3) already incorporate several fidelities, trace observations and the cost of extending runs. [Hyperband, §3](https://arxiv.org/pdf/1603.06560#page=6) allocates resources across configurations. Neither a proxy score nor a promoted configuration is itself a verified hit.
- [AlgoPerf, §§4.2.1 and 4.5](https://arxiv.org/pdf/2306.07179#page=30) benchmarks wall time to target with periodic evaluations outside its timing clock. [MLPerf Training, §4.1](https://arxiv.org/pdf/1910.01500#page=8) records quality evaluations at prescribed intervals. Changing that interval and charging its cost defines a different experiment. Avoid leaderboard comparisons.

## The cost of missing a hit

Pair dense monitoring $D$ with a subset $A$ of the same checks, matching initialization, batches, learning rate, horizon and target. Require passive checks that leave training unchanged. Let $T$ be total elapsed time across all attempts, $V$ the validation portion, $U=T-V$ and $S$ the number of detected successes. A sparse success implies a dense success. Then $M=S_D-S_A$ counts starts missed through the horizon. With both solve counts positive and $R_D=T_D/S_D$, sparse monitoring is faster per solve exactly when

$$
V_D-V_A > (U_A-U_D) + R_D M .
$$

Cross-multiplying $T_A/S_A<T_D/S_D$ gives the identity. Delayed successes still count but their extra training time enters $U_A$. Record misses separately from delays, charge failures and leave zero-solve ratios undefined. Two validation paths can share a first hit at step 35 but differ at 40. An archive ending at 35 cannot score a policy that skips 35. Use complete development paths for schedule search and paired live runs for elapsed comparisons.

## Tests that could defeat the claim

1. **Beat static timing.** With checks at 0 and 80 compulsory, the five-update grid admits 32,768 static schedules. Search them on development trajectories using an explicit cost model, then freeze and time the chosen rule. A development winner under predicted cost is no guarantee of the best wall time. Include periodic checks and a baseline checking only at 0 and 80. A win only over dense checks supports thinning, leaving the value of conditioning on training signals unresolved.
2. **Separate optimization from observation.** Offer all schedule families the same AdamW learning-rate choices and tuning resources. Include a rate-only control. A fixed versus cosine comparison is a natural stress test given [Loshchilov and Hutter, Fig. 1](https://arxiv.org/pdf/1711.05101#page=5). Apply the missed-hit identity only within a common trajectory. For a lower-fidelity alternative, screen on a fixed progress subset, charge screening and full confirmation, and count skipped true hits.
3. **Retest on fresh starts.** Lock the controller, baselines, targets, acceptable miss rate and independent quality check before evaluation. Randomize timing order, charge feature extraction and decisions, and report tuning and setup separately. Compare paired uncertainty by task. Reusing previously inspected panels limits inference to new starts on those fixed data. A faster run that fails the quality or miss criterion fails the practical claim.

The candidate contribution is a measured account of when validation savings survive delayed and lost hits under competitive training choices. The accounting identity is elementary. This targeted comparison cannot establish priority.

## Does conformal calibration make the scheduling result original?

[Howe, §§3 and 5.3](https://arxiv.org/pdf/2609.19000#page=7) already forecasts when a behavioral criterion is first crossed during neural training and calibrates intervals across seeds. [Yang and Zhang, §3.1, Theorem 1](https://arxiv.org/pdf/2607.26887#page=6) calibrate an upper bound on the first satisfactory image reconstruction. They explicitly identify the problem with a transient crossing. The loss can rise again before the recommended stop. Both are preprints.

[Liang et al.](https://proceedings.mlr.press/v202/liang23i.html) reuse early-stopping data for conformal inference on model predictions. Risk control also governs [early exits in inference](https://papers.neurips.cc/paper_files/paper/2024/file/ea5a63f7ddb82e58623693fd1f4933f7-Paper-Conference.pdf#page=3) and [reasoning budgets](https://proceedings.mlr.press/v306/wang26hd.html). Our [first-hit score](THEORY.md) directly applies [Gupta et al., Eq. 2 and Proposition 1](https://arxiv.org/pdf/1910.10562#page=5). The schedule family expands with the calibration radius. Validation accuracy itself can fluctuate.

The narrower question is whether paying to check **at** the dense first hit can save time across restarts. On successful paths, step 80 is always an upper bound on the first hit. A schedule checking only 0 and 80 can still miss every interior crossing that vanishes by step 80. Compare Repaired with Tail at the same nominal retention and with BestMask to measure the cost of restoring checks. Coverage averages over calibration and a new dense success. It cannot certify a speedup, guarantee this fitted schedule's realized miss rate or justify selecting the fastest family on the evaluation results.

## What can a log ending at the first hit support?

[Viscolani, §2](https://www.numdam.org/item/RO_1991__25_2_203_0.pdf#page=3) charges for finite-horizon inspections and delay until a failure is detected. [Hohzaki and Iida](https://doi.org/10.15807/jorsj.37.64) already optimize costly search for a target that can disappear, minimizing expected cost minus reward under a lifetime model. Bounding missing outcomes before choosing a robust action also has precedent in [Stoye](https://stoye.economics.cornell.edu/docs/PIMRTC.pdf).

Here one completion is worst for **every** static schedule. Let every unobserved check after the first hit fail. With passive checks, unrestricted continuations and fixed positive prices, this maximizes work and minimizes detections simultaneously. The [solver](censored.py) uses [Dinkelbach’s fractional optimization](https://pubsonline.informs.org/doi/10.1287/mnsc.13.7.492). The specific simplification is that each retained first hit saves all remaining updates and checks, so a backward pass needs only the number of later checks selected at each grid point. This bounds modeled cost per detection on the logged starts. Actual recovery after a skipped hit remains unknown.
