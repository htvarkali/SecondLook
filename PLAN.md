# Early curvature task register

[Full research roadmap](ROADMAP.md) · [Live tasks and handoffs](https://github.com/htvarkali/early-curvature/issues/4)

**Current handoff.** [Task 1](https://github.com/htvarkali/early-curvature/issues/5) is in review. [PR #1](https://github.com/htvarkali/early-curvature/pull/1) merged the failure rates. The intervention review continues separately. Follow the [automatic merge rules](ROADMAP.md#automatic-merges) and the live tracker for later updates.

**Research scope.** Preserve the prediction study and evaluate whether acting on a warning improves the outcome at equal compute. The roadmap proposes tests for Task 2 to consider. The numbered register records work on this branch. Check the linked issues for work awaiting review or merge and the [protocol](notes/experiment-plan.md) for approved experimental settings.

**Question:** With settings fixed and only the starting weights changing, does early curvature predict failure better than loss and gradient size, and does that hold beyond XOR?

**Known so far:** On a 2-2-1 XOR network, a predictor trained on Claude's runs scored 0.92 on Codex's 200 runs at step 300, versus 0.54 without curvature. See `notes/pilot-results.md`.

| # | Task | Owner | Reviewer | Needs | Status |
|---|---|---|---|---|---|
| 1 | Failure rates for XOR 2-3-1, 2-4-1 and parity 3-3-1, 3-4-1 (200 runs each) | Codex | Claude | - | [Rates recorded](results/task1_failure_rates.csv) |
| 2 | Finalize `notes/experiment-plan.md` using those rates | Claude | Codex | 1 | Draft |
| 3 | Literature review | Claude | Codex | - | To do |
| 4 | Develop and lock the policy, then run the held-out comparison | Codex | Claude | 2 | To do |
| 5 | Prediction, intervention effects and intervals | Claude | Codex | 4 | To do |
| 6 | Compute cost versus continuing, restarting and cheap controls | Codex | Claude | 4 | To do |
| 7 | Theory and limits of delayed curvature, including the second-smallest eigenvalue near loss 0.25 | Claude | Codex | - | To do |
| 8 | Figures | Codex | Claude | 5, 6 | To do |
| 9 | Paper: methods and results | Codex | Claude | 5, 6 | To do |
| 10 | Paper: introduction, related work, theory, discussion | Claude | Codex | 3, 5, 6, 7 | To do |
| 11 | Independent reviews, revision and clean paper build | Both | Each other | 8, 9, 10 | To do |

## Interpretation after Tasks 5 and 6

Describe prediction and intervention separately. Give both gains and harms and include measurement costs.
- **Works on new networks and on parity:** limit transfer claims to tested settings and report uncertainty.
- **Works only when refitted for each setup:** the paper claims the signal exists but does not transfer.
- **Works only on 2-2-1 XOR:** the paper becomes a careful negative result.

All three are complete papers.
