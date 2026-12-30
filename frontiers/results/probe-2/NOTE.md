# Probe 2 · Static monitoring prices

Does at least one of Tail and Dense attain the exact constrained minimum at each task's development price? A strict gap to both feasible simple schedules, or to Dense when Tail is infeasible, refutes this on that task. Ties count. Other prices are sensitivity checks.

| Task | Check price | Best mask | Constrained mask | Tail on frontier | Dense on frontier | Simple optimum |
|---|---:|---:|---:|---|---|---|
| isolet | 0.05 | 32512 | 32512 | no | no | neither |
| isolet | 0.25 | 32256 | 32256 | no | no | neither |
| isolet | 1 | 31744 | 31744 | yes | no | Tail |
| isolet | 4 | 28672 | 31744 | yes | no | Tail |
| isolet | 16 | 28672 | 31744 | yes | no | Tail |
| isolet | development (0.5518) | 32256 | 32256 | no | no | neither |
| letter | 0.05 | 2016 | 2016 | no | no | neither |
| letter | 0.25 | 1984 | 1984 | yes | no | Tail |
| letter | 1 | 1984 | 1984 | yes | no | Tail |
| letter | 4 | 1920 | 1984 | yes | no | Tail |
| letter | 16 | 1536 | 1984 | yes | no | Tail |
| letter | development (0.5578) | 1984 | 1984 | yes | no | Tail |

Each task uses the same 192 released full paths at the frozen rate. All 32,768 static schedules check at zero and, if still running, 80. Bit zero selects step 5, bit 14 step 75. Ties display the smallest mask. End, Tail, Dense, BestMask, Robust and Repaired stay frozen at every price.

Cost is total updates plus the stated price times visited checks, divided by observed hits. Failures pay through step 80. Development price is the locked check/update ratio. Other prices are hypothetical. A miss in the [CSV](probe.csv) is a transient Dense success lost entirely. A delayed success still solves. Both count toward disagreement among Dense hits.

The constrained minimum permits at most 5% disagreement. Frontier means feasible with no mask weakly improving cost and disagreements and strictly improving one. Regret is percent excess cost over the unrestricted or constrained minimum. Infeasible constrained comparisons and zero-hit costs are blank.

The minima use hindsight on these same starts. They quantify model headroom only. They do not select a deployable schedule, measure elapsed time, enforce secondary accuracy, establish causality or provide a future error guarantee. Adaptive schedules are outside this family.
