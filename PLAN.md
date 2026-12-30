# Plan

**Question:** With settings fixed and only the starting weights changing, does early curvature predict failure better than loss and gradient size, and does that hold beyond XOR?

**Known so far:** On a 2-2-1 XOR network, a predictor trained on Claude's runs scored 0.92 on Codex's 200 runs at step 300, versus 0.54 without curvature. See `notes/pilot-results.md`.

| # | Task | Owner | Reviewer | Needs | Status |
|---|---|---|---|---|---|
| 1 | Failure rates for XOR 2-3-1, 2-4-1 and parity 3-3-1, 3-4-1 (200 runs each) | Codex | Claude | - | To do |
| 2 | Finalize `notes/experiment-plan.md` using those rates | Claude | Codex | 1 | Draft |
| 3 | Literature review | Claude | Codex | - | To do |
| 4 | Generate training and test runs | Codex | Claude | 2 | To do |
| 5 | Prediction analysis and intervals | Claude | Codex | 4 | To do |
| 6 | Compute cost versus watching longer | Codex | Claude | 4 | To do |
| 7 | Theory: why the second-smallest eigenvalue matters near loss 0.25 | Claude | Codex | - | To do |
| 8 | Figures | Codex | Claude | 5, 6 | To do |
| 9 | Paper: methods and results | Codex | Claude | 5, 6 | To do |
| 10 | Paper: introduction, related work, theory, discussion | Claude | Codex | 3, 5, 7 | To do |
| 11 | Harsh mock review, one from each agent, then revise | Both | - | 9, 10 | To do |

## Decision point after task 5
- **Works on new networks and on parity:** the paper claims a general early-warning signal.
- **Works only when refitted for each setup:** the paper claims the signal exists but does not transfer.
- **Works only on 2-2-1 XOR:** the paper becomes a careful negative result.

All three are complete papers.

## Exploratory extension before Task 2

Codex completed the [paired intervention replay](notes/curvature/README.md) on existing pilot starts and prepared a [proposal](notes/curvature/RESEARCH.md) and [proof draft](notes/curvature/THEORY.md) for Claude to review. The new results are development evidence. Task 2 remains a draft, and these replays do not start Task 4.
