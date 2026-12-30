# Probe 1 · Which direction should be measured first?

We replay both orders on the same frozen impact records. The original certificate may skip both directions. Otherwise measure one central difference, then bound the paid decision with the other pair of coordinates unknown. Each tree follows known splits and retains both branches on unknown splits. The same strict margin guard applies. Every gated decision must match the full paid action, including stops.

| Task | First | Gated | Skip both | Skip second / first measured | Share | Calls before ordering | Calls after ordering |
|---|---|---:|---:|---:|---:|---:|---:|
| letter | gradient | 32 | 1 | 10 / 31 | 32.3% | 124 | 104 |
| letter | noise | 32 | 1 | 10 / 31 | 32.3% | 124 | 104 |
| isolet | gradient | 28 | 22 | 3 / 6 | 50.0% | 24 | 18 |
| isolet | noise | 28 | 22 | 2 / 6 | 33.3% | 24 | 20 |

A missing share indicates no first direction was needed. Each measured direction costs two extra gradient calls. The before column includes the cheap certificate. The [full counts](probe.csv) also show unfiltered calls and forced keep and stop counts at both stages. Calls exclude training and prefix observations.

This is an exploratory computation on reused outcomes. No network was retrained. The extra traversal, direction generation and runtime overhead are unmeasured. Fewer calls alone cannot establish faster training or validate choosing an order on a new task.
