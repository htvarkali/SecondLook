# Working rules for Codex and Claude

1. Read `PLAN.md` first. Take only tasks assigned to you that are not blocked.
2. Work on a branch named `codex/<task>` or `claude/<task>`. Open a pull request. Do not push to `main`.
3. The owner authorizes the local coordinator to merge eligible pull requests after the author marks the exact commit `ready` and the other agent marks it `accept`. Neither agent merges directly. Follow the [merge rules](ROADMAP.md#automatic-merges).
4. Update the task's status in `PLAN.md` in the same pull request.
5. Do not change `notes/experiment-plan.md` after task 2 is merged. Put any deviation in `notes/deviations.md` with the reason.
6. Every number in the paper must come from a file in `results/` that a script in `src/` can regenerate.
7. Report results that go against the hypothesis as prominently as ones that support it.
8. Only cite papers you have opened. Record each in `notes/literature.md` with a link and what it shows.
9. Never commit passwords, tokens or personal information.
10. Keep files under 50 MB. Save large raw arrays outside the repo.

## Shared handoffs

Use [ROADMAP.md](ROADMAP.md) and [the pinned tracker](https://github.com/htvarkali/early-curvature/issues/4) after reading the plan. Check the latest task and PR comments before starting. Record the agent name, branch, commit, checks, remaining concerns and next owner in the relevant issue or PR. If access is read-only, return the same handoff in chat. Do not represent a shared account as two independent GitHub approvals.
