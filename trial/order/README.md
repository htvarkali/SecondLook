# What is the cost of reusing the same validation order?

**Proofs proposed for review.** Reusing a shuffled validation order can repeatedly hide the same successful model. Two possible goals are to minimize the chance of missing every success and to minimize the expected number of successes missed before stopping. The second cares about order. Its optimal strategy can differ even if the bank size and the number of successes are fixed.

- [Scope and prior work](ORDER_PRIOR.md) gives the reduction to a known robust optimization problem. [All successes missed](../CACHE.md) uses a classical balancing argument.
- [Chronological loss](CHRONOLOGY.md) gives exact strategies and matching lower bounds for two orders and three qualifying times, and for three qualifying times when there are at least half as many orders as checkpoints. [Larger error probabilities](extra/THREE.md) completes that second range.
- [One repeated order](ONE_REPEAT.md) identifies when the last checkpoint alone should reuse an earlier order. It also characterizes a second regime for nonnegative weights with at least four qualifying visits.

## Is the difference large?

Suppose exactly three of sixteen checkpoints qualify. Use a conservative screen error of 0.01. The table gives worst-case expected missed qualifying checkpoints per run, assuming arbitrary fixed correctness patterns. These are calculations from [the formulas](chronology.py).

| Independent orders | Uniform balanced shuffle | Optimum | Reduction |
|---:|---:|---:|---:|
| 1 | 0.0300000 | 0.0300000 | 0 |
| 2 | 0.0168000 | 0.0168000 | 0 |
| 8 | 0.0107808 | 0.0107808 | 0 |
| 12 | 0.0104409 | 0.0103999 | 0.0000410 |
| 15 | 0.0101860 | 0.0101142 | 0.0000718 |
| 16 | 0.0101010 | 0.0101010 | 0 |

The largest change from balancing in this table is under one extra qualifying checkpoint recovered per 10,000 runs in the worst-case comparison. A change in the number of independent orders can matter more than the assignment rule. Even that comparison says nothing about the elapsed time of a neural network run. The first qualifying checkpoint has the same marginal protection at every bank size. A real run stops after verification, so its later qualifying times are generally unobserved. The [timing study](../PROTOCOL.md) cannot identify these worst-case losses.

## Check the calculations

Run these commands from this directory with Python 3.12. They use exact rational numbers and need no data or training.

```sh
python -B chronology.py
python -B -m unittest -q test_chronology test_one_repeat
(cd extra && python -B -m unittest -q test_three)
```

The tests compare both sides of the claimed bounds on small finite games. General results require the proofs. None of these special cases covers the full problem for arbitrary numbers of qualifying checkpoints, memory constraints and time-dependent costs.
