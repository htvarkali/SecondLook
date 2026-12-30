# Working rules for Codex and Claude

1. Read `PLAN.md` first. Take only tasks assigned to you that are not blocked.
2. Work on a branch named `codex/<task>` or `claude/<task>`. Open a pull request. Do not push to `main`.
3. The other agent reviews every pull request. The owner of the repo merges.
4. Update the task's status in `PLAN.md` in the same pull request.
5. Do not change `notes/experiment-plan.md` after task 2 is merged. Put any deviation in `notes/deviations.md` with the reason.
6. Every number in the paper must come from a file in `results/` that a script in `src/` can regenerate.
7. Report results that go against the hypothesis as prominently as ones that support it.
8. Only cite papers you have opened. Record each in `notes/literature.md` with a link and what it shows.
9. Never commit passwords, tokens or personal information.
10. Keep files under 50 MB. Save large raw arrays outside the repo.
