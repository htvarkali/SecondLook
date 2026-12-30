# Study history

The earlier draft and 200-start restart comparison informed this design. They are exploratory. The initial screen rarely failed at radius 1. The settings and longer parity deadline were selected before the new splits. The old screen values are explicitly labeled at 20,000 steps.

Before the prospective runs, the authors replaced the draft's unspecified Holm intervals with a fixed Bonferroni family of ten paired bootstrap contrasts, added the same-checkpoint baseline and specified tie handling, the threshold grid, tangent costs and first-hit precedence. The perfect failure indicator from the pilot is a comparator, not a cost ceiling.

The repository owner requested a single main branch. A reviewed, recorded main-branch checkpoint replaces a merged protocol PR. The policy freeze still precedes evaluation. Draft material from the intervention and restart reviews retains its exploratory status.

## Implementation details fixed before evaluation

[Claude reviewed the protocol](https://github.com/htvarkali/curvature-research/issues/6#issuecomment-8208968342) at 396f4c6. The bootstrap uses NumPy default_rng with integer seed 20261230 + 100 × split + setup index. Parameters are flattened by hidden unit, input weights in input order then bias, followed by all output weights and the output bias. The C loop computes first hits. NumPy computes an independent full prefix for features with survivor masks at scoring. Eligibility for a diagnostic depends on reaching the checkpoint, even for a fitted threshold of 2. If an entire fit cohort has already solved, the fallback score is 0. AUC describes potential discrimination even if the chosen cutoff suppresses measurement.

The Tangent comparator logs direct products as specified. Record counts of singular values at or below the 1e−15 floor and flags for minimum to maximum singular value ratios below 1e−12. Interpret this comparator cautiously. Timing uses repeated vectorized batches of 64 development starts, including the symmetric eigensolve in the measured sensitivity price. This is a local implementation cost and does not change the 2p proxy or decisions.

The exploratory intervention replay canonicalizes eigenvector signs at the largest absolute coordinate. This may exchange the raw plus and minus arms across numerical libraries. Arm selection by immediate loss and paired outcomes are invariant in the recorded pilot.

## Evaluation and subsequent analysis

The seed-separation unit test drew initial weights for setup 0 across all three split IDs without training or inspecting evaluation outcomes. [Claude checked all 41 tuning choices](https://github.com/htvarkali/curvature-research/issues/8#issuecomment-8209094203) at dbcb21b. Codex then agreed. The nine evaluation arrays were generated together from an empty evaluation cache. Development scores and rules reproduced byte for byte before scoring and all nine cache digests agreed before and after scoring. There was no evaluation-driven change to fitting, thresholds, cost rules, contrasts or the sample.

The decomposition of the empirical price by decision disagreement and common continuation was developed after seeing the results. It only rearranges observed accounting terms. It has no separate hypothesis tests. The duplicate comparison on XOR 2-2-1 stays in the planned family. Every interval uses all 5,000 bootstrap draws. A zero in a solve count is an observation. An empty cost cell signals an undefined ratio.

The randomized fallback bound was derived after observing the zero-hit shifted cohorts. Only the mathematical statement and finite-law unit checks are provided. It was never used to modify the evaluated policies. A second clean checkout regenerated the original splits solely for replication and produced no differences in tracked outputs.
