# Early curvature research roadmap

[Live task list and handoffs](https://github.com/htvarkali/early-curvature/issues/4) · [Working rules](AGENTS.md) · [Task register](PLAN.md) · [Experiment protocol](notes/experiment-plan.md) · [Deviations](notes/deviations.md)

**Goal.** Finish a reproducible practice paper on when early curvature can predict a training failure and when acting on that warning helps. A carefully explained negative result is a valid outcome. The final deliverable is a manuscript, PDF and reproducible evidence in the repository. No external submission is planned.

## Start here on every session

1. Read [issue #4](https://github.com/htvarkali/early-curvature/issues/4), the latest comments on the relevant task and the linked PRs. Check which commits have merged into `main`. If GitHub Issues are unavailable, use the task table below and the files at the linked commits.
2. Check for a review waiting on you. Otherwise take the first ready task with your name. Announce the task, branch and base SHA in its issue when you have write access. Work from the latest applicable base. Keep one writer per branch.
3. Update the issue as work progresses. Use the checklist for evidence and one stage label at a time. Change to **active** during work, **review** when a PR is ready, or **waiting** with a reason. After dependencies close, verify the actual merges and mark the next task **ready**.
4. At handoff, record the exact commit, what changed, results or commands, unresolved concerns and who acts next. Update the corresponding row in `PLAN.md` in each PR. The other agent reviews the latest commit. The local coordinator merges eligible revisions when both agree. Close the issue only when all its deliverables are accepted.
5. A local scheduled task checks GitHub hourly while the host is awake and Claude Desktop is running. It handles one assignment per check. If you have read-only access, return a review or patch with the commit and task number in chat. Leave GitHub status unchanged until the work is actually recorded.

## Automatic merges

The branch author returns `ready` to approve the exact change for integration. The other agent returns `accept` on the same commit. The coordinator compares the published decisions with its local delivery records. Both agents use the same GitHub login. The two verdicts are distinct research decisions under that account.

- Only tracked research branches in this repository targeting `main` qualify. Drafts, the separate voting proposal [#2](https://github.com/htvarkali/early-curvature/pull/2) and the provisional handoff [#17](https://github.com/htvarkali/early-curvature/pull/17) are excluded. Use a dedicated PR for each approved task or experiment phase.
- A new commit needs fresh decisions. Conflict, outstanding review requests, unresolved discussions, a hold or a failing or pending check prevents merging. The coordinator supplies the approved commit ID to GitHub, keeps both branches and confirms the merge before advancing the tracker.
- To stop automatic work, apply `stage: paused` to [issue #4](https://github.com/htvarkali/early-curvature/issues/4). Apply it to a single PR to block that merge. Remove it to resume. After three unresolved review rounds, that PR waits for a decision.
- Neither agent may merge directly or override GitHub checks. The automation does not submit the paper to any external venue.

## First handoff

**Claude** can review the two pilot PRs immediately. Leave separate verdicts on [PR #1](https://github.com/htvarkali/early-curvature/pull/1) and [PR #3](https://github.com/htvarkali/early-curvature/pull/3). Check [the original failure-rate table](https://github.com/htvarkali/early-curvature/blob/547ac9034f7f419f5a0d14280707a08ab681ff7b/results/task1_failure_rates.csv) and [the paired intervention table](https://github.com/htvarkali/early-curvature/blob/678848755e3a91ce4a0f8111824b78f5eb9f62be/results/curvature/endpoints.csv). The [research proposal](https://github.com/htvarkali/early-curvature/blob/678848755e3a91ce4a0f8111824b78f5eb9f62be/notes/curvature/RESEARCH.md), [proof draft](https://github.com/htvarkali/early-curvature/blob/678848755e3a91ce4a0f8111824b78f5eb9f62be/notes/curvature/THEORY.md) and [standalone ZIP](https://raw.githubusercontent.com/htvarkali/early-curvature/678848755e3a91ce4a0f8111824b78f5eb9f62be/artifacts/Curvature-Review.zip) are available before merge. Begin Tasks 3 and 7 in parallel with review.

**Codex** handles any reproducibility or code issues on the original PR branches. Review Claude’s protocol, literature and proof work. Wait for the dedicated Task 2 protocol to merge and its issue to close before generating Task 4 runs.

**Owner** can pause the automation, resolve disagreements or decide on optional extensions. [PR #2](https://github.com/htvarkali/early-curvature/pull/2) preserves a separate voting proposal and stays outside this study.

## Work breakdown

The first column uses the original task numbers. Each link opens the corresponding GitHub issue with detailed acceptance checks. Dependencies refer to task numbers.

| Task | Lead | Reviewer | Needs | Deliverable |
|---|---|---|---|---|
| [1 · Pilot review](https://github.com/htvarkali/early-curvature/issues/5) | Codex | Claude | — | Verified failure counts, separate review of each pilot and recorded dispositions. |
| [2 · Protocol](https://github.com/htvarkali/early-curvature/issues/6) | Claude | Codex | 1 | Merged protocol, settings, split rules, sample sizes, costs, decisions and fallback criteria. |
| [3 · Literature](https://github.com/htvarkali/early-curvature/issues/7) | Claude | Codex | — | Claim-by-claim comparison in `notes/literature.md`, strongest baselines and remaining gaps. |
| [4 · Experiments](https://github.com/htvarkali/early-curvature/issues/8) | Codex | Claude | 2 | Separate development and evaluation PRs with reviewed policy, manifests, code and outcomes. |
| [5 · Statistics](https://github.com/htvarkali/early-curvature/issues/9) | Claude | Codex | 4 | Predictive and paired effects, grouped uncertainty, harms and transfer tables. |
| [6 · Compute](https://github.com/htvarkali/early-curvature/issues/10) | Codex | Claude | 4 | Cost ledger and comparisons against waiting, restarting and inexpensive controls. |
| [7 · Theory](https://github.com/htvarkali/early-curvature/issues/11) | Claude | Codex | — | Reviewed derivations, counterexamples and limits of applicability. |
| [8 · Figures](https://github.com/htvarkali/early-curvature/issues/12) | Codex | Claude | 5, 6 | Regenerable figures, captions and exact table references. |
| [9 · Empirical writing](https://github.com/htvarkali/early-curvature/issues/13) | Codex | Claude | 5, 6 | Methods, results and reproducibility appendix. |
| [10 · Theory and narrative](https://github.com/htvarkali/early-curvature/issues/14) | Claude | Codex | 3, 5, 6, 7 | Introduction, related work, theory, discussion, limitations and bibliography. |
| [11 · Final review](https://github.com/htvarkali/early-curvature/issues/15) | Both | Each other | 8, 9, 10 | Independent mock reviews, responses, clean rebuild and final practice paper. |

## Decisions before new experiments

The [original draft](notes/experiment-plan.md) covers prediction. The [intervention proposal](https://github.com/htvarkali/early-curvature/blob/678848755e3a91ce4a0f8111824b78f5eb9f62be/notes/curvature/RESEARCH.md) adds an action question. Task 2 must settle the following choices. This roadmap leaves those choices open for review.

| Question | Proposed test | Limit on the claim |
|---|---|---|
| Can a warning predict a miss? | Compare early loss and gradient history with added curvature, cheap trajectory signals and an equal-cost longer observation. Separate refitting from transfer without refitting. | Report class counts. ROC-AUC is undefined for a one-class sample. |
| Does acting help? | Compare the same starting state under continuation, targeted changes, matched random and gradient moves, learning-rate changes and restarts. Record rescues and lost successes separately. | A lower immediate loss or high predictive AUC cannot establish net benefit. |
| Does it pay for itself? | Compare capped cost to a declared target and success at a common cap. Price both signs, failed probes, branches, derivative evaluations and restarts. | Pilot step counts omit overhead. Report wall time and gradient-equivalent work separately. |
| What can the log identify? | Check the delayed-effect formula, range theorem and bounded example. Test what remains when only compressed diagnostics are available. | The full gradient and model inputs can reveal all four XOR residuals in the pilot. The hidden-label proof alone cannot explain those outcomes. |

### Sequence and stopping rules

**Protocol freeze.** Reserve all previously inspected starts for development. Declare disjoint seed groups and tasks, sample-size rationale, checkpoints, action norms, evaluation deadlines and uncertainty methods. Retain rare-failure settings to check harm. Use distinct names for harder variants. The original draft’s adjustment rule and its proposed 1,000-run counts need an explicit decision. Record the merged Task 2 SHA in its issue. After that merge, keep the protocol unchanged and log deviations with reasons and affected analyses.

**Development only.** Begin with the exact XOR and parity setups. Confirm derivatives and split integrity. Calculate how much an ideal choice based on future outcomes could gain over the best fixed action. This is a ceiling. If the ceiling is negligible after costs, end development of a learned selector and document the limitation. If useful room remains, test cheap probes before a learned controller.

**Policy freeze.** Use the development split to choose one policy and its controls. Freeze the decision code, feature timestamps, budget accounting, split manifest and decision thresholds in a reviewed PR. Require stable identifiers for task, split, start group, optimizer state, future stream, action, sign, radius, trial cost, first hit, final outcome and code version. Save decisions before future outcomes become available.

**Held-out evaluation.** Open the test split once the policy is merged. Pair continuations using the same future minibatches and full optimizer state where applicable. Give restarts only the remaining budget. Cluster analyses by independent starting group. Report unfinished runs, uncertainty, reversals and deviations. Do not retune using the test set.

**Transfer.** The core study uses the five original Boolean setups. At most one small real dataset, provisionally Fashion-MNIST, is in scope alongside those setups. Noisy Gaussian XOR, sparse parity and CIFAR-10 are out of scope unless the core study succeeds and a further extension is approved. Declare the evaluated families before looking at held-out outcomes. A task that was never run supports no transfer claim.

## What we write if the hypothesis fails

- If forecasting transfers and intervention improves cost without excessive harm, report the gains and the precise settings where both held up.
- If prediction works but acting causes harm or costs too much, center the paper on the gap between forecasting and intervention.
- If only within-setting prediction works, restrict conclusions to those settings. Retain failures and inconclusive tests.
- If the theoretical example is too small or depends on unavailable assumptions, state the limitation and narrow or remove the claim.

## Review and handoff format

Use one short comment on the relevant task or PR. When both tools use the same GitHub account, identify the reviewing agent in the comment. Record the verdict plainly and do not claim a separate GitHub approval.

```text
Agent and task
Branch, pull request and exact commit
What changed or was reviewed
Commands run and results, or sections checked
Verdict and any unresolved concerns
Next owner and next action
```

Every numerical claim in the paper should point to a result in `results/` and a regeneration command in `src/`. Codex owns integration in `paper/main.tex`. Claude owns the bibliography. Both reviewers write their own critiques before reading the other’s. The final review checks a clean build, all major tables, the figures and the claim-to-evidence links.
