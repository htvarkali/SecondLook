# Can a shared budget change the conclusion?

The 36 packed full starts per task supply the exact paths through first hit or horizon. Each row anchors total time W to the same observed wall clock and subtracts L mean full prices to estimate a residual U. The [theorem](THEORY.md) uses these additive prices. B is the residual plus the cheapest expected costs of failed checks. Both must be nonnegative here. The separate and shared columns upper-bound savings in expected time per verified hit. The raw column allows misses to reduce total time, even at a cost in detections. All use 1% per check. None is a live speedup.

| Task | Price model | L | S | W s | U s | B s | Separate | Shared | Raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| noisy100 | grid | 97 | 36 | 13.331 | 10.553 | 11.965 | 2.4906% | 2.5149% | 2.5798% |
| noisy100 | eager | 97 | 36 | 13.331 | 9.618 | 11.641 | 2.2433% | 2.3409% | 2.4017% |
| noisy100 | deferred | 97 | 36 | 13.331 | 9.618 | 11.604 | 2.5117% | 2.6198% | 2.6889% |
| tiny200 | grid | 212 | 36 | 16.531 | 10.365 | 14.494 | 5.9174% | 5.9925% | 6.0452% |
| tiny200 | eager | 212 | 36 | 16.531 | 8.044 | 14.151 | 5.4167% | 5.6799% | 5.7342% |
| tiny200 | deferred | 212 | 36 | 16.531 | 8.044 | 14.018 | 6.2043% | 6.4840% | 6.5427% |

## Is delaying the gather cheaper?

The old grid uses 11 prefix lengths with free ordering and 12 timing blocks. The new test uses three lengths and includes making a new permutation. Eager gathers the entire panel up front. Deferred gathers the rest only if needed. Both include scoring, reading, counting and packing. The direct full control does no shuffling. Each of the 13 timed blocks per head rotates a shuffled order of the 13 paths. Each path visits each slot once. We checked all correctness bits against the original order after applying the permutation. Labels and inputs are synthetic and paths are forced. Timing differences can reflect hardware noise. Only compare eager with deferred within this test. The two price grids have different full prices and available actions.

| Outputs | Gather | Prefix | Full ms | Reject ms | Complete ms |
|---:|---|---:|---:|---:|---:|
| 100 | eager | 1536 | 38.279 | 15.757 | 45.325 |
| 100 | eager | 2560 | 38.279 | 22.254 | 43.353 |
| 100 | eager | 3584 | 38.279 | 27.231 | 44.200 |
| 100 | deferred | 1536 | 38.279 | 12.677 | 45.203 |
| 100 | deferred | 2560 | 38.279 | 18.764 | 45.533 |
| 100 | deferred | 3584 | 38.279 | 26.236 | 46.520 |
| 200 | eager | 1536 | 40.033 | 15.118 | 47.681 |
| 200 | eager | 2560 | 40.033 | 21.875 | 59.887 |
| 200 | eager | 3584 | 40.033 | 27.978 | 47.016 |
| 200 | deferred | 1536 | 40.033 | 13.090 | 45.761 |
| 200 | deferred | 2560 | 40.033 | 19.911 | 46.153 |
| 200 | deferred | 3584 | 40.033 | 26.867 | 47.238 |

In addition to the direct option, a blind 1% skip with a free skip path can save at most 1% of the entire full validation bill before charging any recovery. This diagnostic changes the menu by allowing zero reads. It cannot alone meet a 5% end-to-end target when U is nonnegative. A fair live comparison still needs sparse full checks and independently trained starts.
