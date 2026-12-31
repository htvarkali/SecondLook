# Can full checks save more time by skipping checkpoints?

[This analysis](schedules.py) was added after the policy freeze. It leaves the [primary protocol](PROTOCOL.md) unchanged. The schedules below skip whole validation opportunities and can therefore lose a passing checkpoint. They are relevant when a later success is acceptable. They have no prospective one-percent guarantee for preserving the first scheduled hit.

## Control families

Use only the frozen late grid through update 480. Select a common fixed set of full checks for all starts on a task, using only its twelve development paths. Recompute every pass bit against the frozen target. Development was logged through the horizon before that target was chosen. A pass need not persist.

* **All checks** retains the full grid.
* **Best late** minimizes total time per hit over every nonempty suffix.
* **Preserve first** retains exactly the distinct first passing steps in development. Every schedule preserving these hits must include all these steps. Additional checks cost time without changing the observed stopping times. This guarantee applies only to the paths used to select the steps.
* **Best subset** minimizes total time per hit over all nonempty subsets, with no constraint on delays or losses. The final check can also be omitted. A run without a selected pass always trains to the horizon.

Report the selected steps, total time and hits on both development and the twenty evaluation starts. Delays count starts whose selected pass is later than the first on the full late grid. Total delay sums those additional updates. Losses count starts with a pass on that grid but none on the selected steps. Starts with no full-grid pass contribute time but no delay or loss. A separate hindsight calculation optimizes on the very evaluation paths being scored. Its optimum bounds the attainable savings for this class on those archived paths only. It is unavailable at deployment.

## Exact optimization

At each step keep the lowest cumulative time for each set of starts still awaiting a hit. Initially every start is active and all setup time is charged. Add the recorded training segment of every active start. Skipping leaves the active set unchanged. Checking adds the full-check cost on each active start and removes the starts passing at this step. A check removing nobody is dominated by skipping. For two prefixes reaching the same active set the number of hits so far and every possible future cost are identical except for time already spent. Keeping only the cheaper prefix therefore preserves optimality. All scheduling decisions are shared across starts. The active set is a calculation on historical paths, never an input required from future starts at run time.

At the horizon divide the surviving costs by the corresponding positive hit counts, and minimize by exact rational comparison. Resolve ties by fewer selected checks and then earlier step sequences in lexicographic order. If no schedule can succeed, the fitted optimum is undefined. The number of states at a step is bounded by two raised to the number of starts, and also by two raised to the number of steps processed so far. [Synthetic tests](test_schedules.py) compare the optimizer against direct enumeration for all pairs of four-step pass sequences.

## Measurement limits

This is additive replay on recorded full trajectories. Include setup, all training through the selected hit or horizon, and only the full checks actually selected through that point. Exclude gaps between timers. Training before the late grid is charged even though its development checks are removed. Applying this calculation assumes identical future training predictions, training durations and check durations when intervening checks are omitted. Skips may alter caching, contention or thermal conditions. The replay cannot establish a measured speedup over a timed arm. It gives no information before the frozen grid.

After validating the receipts with the main analyzer, run `python synthesis/priority/schedules.py` from the repository root. Output is JSON. `fitted` selects schedules on development and `evaluation_hindsight` selects on evaluation.
