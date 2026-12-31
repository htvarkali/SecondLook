# Timing forecast freeze

This commit fixes the complete timing protocol, code, raw calibration prices, forecasts and policies before any evaluation measurement. The design received two internal Codex checks of the same three source files. The reviewers examined the error restriction, archive split, randomized pairing and declared criteria. These are AI checks, with no external peer review. The protocol and implementation build on Claude's working draft. Codex coordinated this release.

Calibration ran on AC power. No system thermal or performance warning was recorded at preflight. The formerly active game process was idle at 0–0.3% CPU across five samples before calibration. The desktop was running, with 16–18% total device utilization at those samples. The machine was not reserved exclusively. Foreground contention and changes in clock speed are possible. The script records load and takes a second price measurement after the evaluation blocks.

The cell forecasts use past counts from four streams. Those public archives had previously been inspected. Loop forecasts use later schedules as declared in [the protocol](PROTOCOL.md). Only the upcoming timing measurements are unseen. No claim about independently held-out training performance follows.

The primary checks are P1, P2 and P3. P1 requires four predicted gains and four predicted losses with intervals excluding zero, regardless of the agreement fraction. L1 and L2 concern replayed schedules. Preserve all 28 cells, all misses, deviations and price changes. The unqualified price ratio printed for the selected single look can differ from the minimum over lengths. No new cutoff or scoring rule is selected from evaluation timings.
