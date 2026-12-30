# When does negative curvature help training?

**Proposed paper**

*From Warning to Intervention: When Can Early Curvature Guide Neural Network Training?*

**Decision.** Keep early curvature. Make the paper about when a warning can guide a useful action. The central question is whether an inexpensive observation can tell us which change, if any, will help a run finish within budget without damaging a run that would have succeeded.

The existing XOR classifier remains a baseline. The proposed new contribution is a mathematical limit on what passive measurements can reveal, paired with an experiment that measures the value of buying extra information before acting.

## The result worth following

I replayed the existing 200 XOR starts. At update 100 I made copies, moved the nine weights and biases by a fixed Euclidean distance in each of two opposite directions, and kept the sign with lower immediate training loss. I compared each copy with the unchanged trajectory from that same start. At radius 0.1 both Hessian choices lowered immediate loss on every start.

| Direction at step 100 | Misses rescued | Successes lost | Misses at 20,000 | Mean capped steps saved |
|---|---:|---:|---:|---:|
| Continue unchanged | 0 | 0 | 33 | 0 |
| Most negative Hessian eigenvector | 5 | 0 | 28 | 567 |
| Second-smallest Hessian eigenvector | 6 | 12 | 39 | −519 |
| Random unit vector | 4 | 6 | 35 | −224 |
| Normalized gradient | 0 | 0 | 33 | 31 |

A miss means final MSE ≥ 0.01. A rescue flips a miss to success. A lost success flips the other way. The time column caps the first observed hit at 20,000 updates and excludes measurement overhead. These are paired, exploratory results on previously inspected data.

Three details change the interpretation.

- **Magnitude matters.** At radius 0.01, the first direction rescued zero and spoiled one. The second rescued one and spoiled zero. For the five-to-zero result at radius 0.1, the unadjusted two-sided paired sign test gives p = 0.0625, even before accounting for multiple comparisons.
- **Sign matters.** At radius 0.1 the opposite sign of the first direction rescued nine and spoiled thirteen. Choosing a sign at random would yield 32.5 expected misses. The cheap immediate-loss check accounts for much of the apparent advantage.
- **A stronger warning can be a worse action.** The second-smallest eigenvalue was a useful early feature in the [original pilot](https://github.com/htvarkali/early-curvature/blob/547ac9034f7f419f5a0d14280707a08ab681ff7b/notes/pilot-results.md). Intervening along its eigenvector created more failures than it prevented at radius 0.1. The two eigenvectors rescued disjoint subsets, but a disjoint result would occur about 34% of the time if two independent uniform subsets of sizes five and six were drawn from 33. There is no evidence yet for two distinct failure mechanisms.

A second implementation reproduced all eight intervention arms, with a separate gradient calculation and complex-step Hessian. This is an implementation check on the same starts. The data are now development data.

### Why the original plan needs a stronger endpoint

The earlier classifier reported 0.919 ROC-AUC versus 0.540 from loss and gradient norm at step 300. The [wider XOR and parity pilots](https://github.com/htvarkali/early-curvature/blob/547ac9034f7f419f5a0d14280707a08ab681ff7b/results/task1_failure_rates.csv) produced just 2, 0, 0 and 1 misses in four groups of 200. Two groups cannot even yield a failure AUC. Keep these low-failure cases as tests of unnecessary intervention. Report time to target and losses at fixed compute on every setup.

Across the archived 1,000 initializations per range, only 10, 17 and 46 starts respectively changed success status across four fixed learning rates at radii 1, 2 and 4. The starts repeat across rates and related initialization scales. This is a check of fixed rates from initialization. It does not settle whether a mid-run rate change works.

## Where the literature leaves room

The search covered ML proceedings, journal articles, arXiv abstracts and full-text searches through December 2026. The newer preprints below are leads, and their reported results have not been independently replicated here. The search cannot establish priority.

| Closest prior work | What it already covers | What our paper must add |
|---|---|---|
| [Mizutani & Dreyfus, NeurIPS 2010, §3](https://proceedings.neurips.cc/paper_files/paper/2010/file/a9b7ba70783b617e9998dc4dd82eb3c5-Paper.pdf#page=6) and [Yang et al., 2025](https://arxiv.org/abs/2501.08341) | Negative curvature and singularities in the nine-parameter XOR setting, along with analyses of its convergence landscape. | Explain a prediction or intervention that generalizes beyond the original architecture. |
| [Sharafi et al., 2025, §VI and Table I](https://arxiv.org/pdf/2405.00743#page=9) | Early dynamical measures predict high final regression loss across initializations in a small three-layer network. | Compare with prefix-only finite-time Lyapunov measures and identify who benefits from a particular action. |
| [Naik et al., 2026 preprint](https://arxiv.org/abs/2608.03709) | Large-scale prediction from early telemetry across configurations. | Separate seed-level variation at fixed hyperparameters from variation across configurations. |
| [Liu et al., NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/3a01fc0853ebeba94fde4d1cc6fb842a-Abstract.html), [Dixit et al.](https://arxiv.org/abs/2101.02625) and [Ding et al., 2026 preprint](https://arxiv.org/abs/2606.04327) | Neuron splitting, saddle escape, and curvature on stationary plateaus. | Distinguish a useful local descent direction from its delayed benefit at a moving checkpoint. |
| [Wu et al., ICLR 2018](https://arxiv.org/abs/1803.02021) and [Metz et al., ICML 2019](https://proceedings.mlr.press/v97/metz19a.html) | Short-horizon bias and difficulties differentiating through optimization. | Characterize what a passive record determines about the sign of a delayed effect. |
| [Altıntaş et al., ICML 2025](https://proceedings.mlr.press/v267/altintas25a.html) and [Kwag et al., 2026 preprint](https://arxiv.org/abs/2606.04212) | Early perturbations can separate training trajectories. Matched branches can test directional effects. | Predict useful versus harmful actions prospectively, with a no-action option. |
| [Liu & Li, 2026 preprint](https://arxiv.org/abs/2608.19762) and [Guo, 2026 preprint](https://arxiv.org/abs/2608.24593) | Delayed first-order effects via optimizer state and short-horizon decisions. | Examine the even component of opposite perturbations, where first-order effects cancel, and separate it from sign selection. |
| [Yang, 2026 preprint](https://arxiv.org/abs/2610.20678) | Spectral indistinguishability, scalar learning curves and active queries for quadratic networks. | Test the sharper question of identical full local observations with opposite delayed effects in smooth nonlinear models. This is a high-priority novelty check. |
| [Barak et al., NeurIPS 2022](https://arxiv.org/abs/2207.08799) and [Anandkumar & Ge, COLT 2016](https://proceedings.mlr.press/v49/anandkumar16.html) | Hidden progress on parity and limits of low-order information at degenerate points. | Analyze effects along a moving trajectory with strictly negative immediate curvature. |
| [Streeter, 2019](https://arxiv.org/abs/1902.08285) and [LiveTrainBench, 2026 preprint](https://arxiv.org/abs/2612.44999) | Adaptive restarts and fixed-budget online supervision with replay. | Beat a serious restart policy or explain quantitatively why the additional measurement costs more than it is worth. |

**Working novelty assessment.** I did not find the exact combination of a sharp range for delayed perturbation curvature, a moving bounded-target sigmoid example, and a prospective test of when to pay for extra information. This is a candidate gap. The chain rule, perturbation experiments, Hessian features and early stopping each have extensive precedents.

## The research program

### 1. Separate forecasting from intervention

At a predeclared checkpoint, estimate both the chance of missing a deadline under continuation and the incremental effect of each action. A run likely to fail can be impossible to rescue. An uncertain run may be easy to spoil.

Use paired branches to label development data. Record continuation, both signs of each perturbation, a gradient step, matched random directions, a development-tuned learning-rate change, and restart. In stochastic experiments share future minibatches across branches and repeat on independent future streams. A restart receives a new initialization and only the remaining budget.

The early classifier can identify risk. A separate decision rule should choose the action with the largest predicted gain after paying for diagnosis. Continue if the gain fails to clear a threshold selected on development data.

### 2. Establish a mathematical limit

The accompanying [proof draft](THEORY.md) develops a draft theorem for square loss. If an observer knows a smooth model, its inputs and an unperturbed training record, but lacks targets, the observed losses, gradients and Hessians constrain the compatible targets to a sphere in a subspace. Projecting one additional vector gives the sharp extreme values of the delayed second derivative for unrestricted real targets. The same calculation gives the worst-case regret of selecting among directions.

A sigmoid construction gives two distinct soft-label tasks with equal baseline losses, gradients and Hessians and identical negative immediate curvature, yet opposite delayed effects after one update. A 90-digit numerical example checks the sign. In this example the effect is tiny. An important next result would be a lower bound with meaningful size under realistic measurement limits.

**The critical limitation** is that all 200 original XOR checkpoints at step 100 have full row rank in their output Jacobians. A full gradient, together with inputs and weights, reveals all four residuals there. The ambiguity theorem does not explain those XOR outcomes. The practical paper must bridge that gap by testing compressed observations, such as a handful of directional measurements, and comparing them with direct trial steps.

### 3. Measure the missing term

For perturbations ±εv, average the two post-training losses and subtract the unchanged loss. This cancels first-order effects. If p and q denote the first and second derivatives of the future parameters with respect to ε, the resulting second-order coefficient is pᵀHp + gᵀq. The first term describes how a linearized change reaches the later loss. The second accounts for the bending of the training path.

In a retrospective calculation starting at step 100 and looking 700 updates ahead, the first term alone got the sign wrong on 30 of 200 starts for the first direction and 40 of 200 for the second. Including both terms matched all 400 finite perturbation signs at radius 0.001. This validates the local calculation. It uses the future reference path and cannot be reported as an online forecast. A controller choosing a particular sign also needs the odd component of the loss response.

### 4. Build a cheap diagnostic and try to beat it

Start with a genuinely cheap policy. From the checkpoint, evaluate both signs of a candidate direction and compare the loss after 1, 4 or 16 updates with the unchanged path. Choose the window on development data. Test whether a Hessian-vector product or a difference of gradients predicts the same effect more cheaply. Do not train a large controller before the simple policies have been measured.

Charge every derivative, discarded branch, both signs, trial update and restart. Report elapsed time and gradient-equivalent work. Compare against an equally long continuation, fixed and adaptive restart, a tuned gradient step, loss and gradient histories, per-example outputs, gradient differences, finite-time Lyapunov measures, two smallest eigenvalues, and random directions with the same sign-selection opportunity. Always report an oracle using future outcomes separately as a ceiling.

### 5. Move beyond the truth table

| Stage | Test | Purpose |
|---|---|---|
| Exact mechanics | Original XOR plus a separate symmetric sigmoid regression example | Verify the derivative identity and isolate the observation limit. |
| Controlled transfer | Wider XOR, parity, noisy Gaussian XOR and sparse parity with irrelevant inputs | Vary width, hidden interactions and nuisance features independently. Use smooth activations first. |
| Small real task | A smooth MLP on Fashion-MNIST with a fixed validation split | Test whether the signal survives ordinary data and whether intervention harms easy runs. |
| Held-out challenge | A small CNN on CIFAR-10 with SGD and momentum, conditional on available compute | Test transfer with minibatches and optimizer state. Include state in every branch. ReLU activation changes require separate empirical treatment. |

Use exact Hessians only for small networks. On larger ones benchmark a small, fixed number of Hessian-vector products against gradient differences and ordinary training. A useful rule should be affordable on the model where it is applied.

## Decision rule before spending heavily

1. **Freeze one development protocol.** Keep the original pilot starts out of all final evaluation. Keep the low-failure settings. Define one checkpoint, action menu, norm scaling, deadline and validation target per task before inspecting test outcomes. A fixed radius in nine coordinates cannot transfer unchanged to a CNN.
2. **First test whether there is room to help.** On separate development starts, compare an oracle that may select the best future branch with the best single action applied to everyone. If that gap is negligible after costs, stop development of a learned selector. If the oracle helps, test how much of its gain a simple short probe recovers.
3. **Run the prospective comparison.** Choose one policy on development data. Evaluate it on untouched seeds and at least one held-out task family. Record decisions before continuing. No future information enters the policy. The main endpoint is mean compute to reach a predeclared target, capped at the budget. Report success at the cap, rescues, lost successes and excess loss separately.
4. **Quantify uncertainty.** Pair by starting state. Group related initialization scales, learning rates and future streams when resampling. Report paired intervals for cost and exact paired tests for binary changes. Estimate the number of new starts from anticipated discordant pairs and a minimum useful effect. A thousand starts alone will not fix a near-zero event rate.
5. **Keep claims proportional.** A provisional engineering target is at least 10% lower capped cost on two held-out families versus the best tuned inexpensive baseline, with paired intervals supporting improvement and a prespecified safety margin for the success rate. This is a proposed project choice. Conferences set no such numeric threshold. If that test fails, pursue the theory only if it predicts a substantial, reproducible limitation beyond a constructed symmetry.

### What would make the paper competitive?

For **ICML**, I would emphasize the sharp information bound and a computationally practical way to use it. For **ICLR**, I would emphasize why useful warnings become harmful interventions and when that mechanism transfers. For **NeurIPS**, I would want the theorem to predict a measurable transition across substantially different tasks, or an unusually convincing negative result about a widely used diagnostic. These are editorial judgments. The official review guides emphasize soundness, originality, evidence and significance. [ICML](https://icml.cc/Conferences/2026/ReviewerInstructions) · [ICLR](https://iclr.cc/Conferences/2027/ReviewerGuidelines) · [NeurIPS](https://neurips.cc/Conferences/2026/ReviewerGuidelines)

### Handoff

**Claude** should try to disprove the range theorem, check the bounded sigmoid construction, and search prior work on unrolled Hessians, moment identifiability and perturbation response. The most important challenge is an example where ambiguity persists at a useful scale under practical measurements.

**Codex** should implement the controlled, cost-matched comparison once the plan is agreed. Keep the original predictive replication in the design. The first major decision is whether the best intervention depends on the run enough to justify forecasting its benefit.

The GitHub experiment plan remains a draft. This memo records exploratory evidence and does not authorize or report a confirmatory run.
