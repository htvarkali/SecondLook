# What does it cost to locate a certificate?

**Development replay only.** A row represents a trajectory halted at its known first hit. Suppose that the first-hit state is available and can be resumed exactly. On row $i$ a purchase through time $t>h_i$ reveals every grid check in $(h_i,t]$. Prices are cumulative, with one setup cost $b\ge0$ per resumed row. If $j(t)$ is the grid index, write

$$
C_i(t)=b+a(t-h_i)+v[j(t)-j(h_i)].
$$

An extension pays only the price difference. This assumes that a partially resumed state remains available for free. The initial dense monitoring, storing all states, memory, solver time and any additional reload costs lie outside this objective.

## An exact hindsight comparator

Each [frontier constraint](SEPARATION.md) restricted to actual misses requires a prefix reaching one of its row deadlines. On the constraints seen so far, consider one action for each row and deadline appearing anywhere in them. Each action covers all earlier requirements on that row. A later unused deadline can shrink to the last requirement it covers, and any duplicate shorter purchase is redundant. Solve the resulting weighted hitting set exactly and test **all** misses exposed by the selected prefixes. Each failed proposal adds a violated constraint, as before. Hence a successful proposal has minimum cost among all certifying prefixes. The attainable optimum can change with setup price.

## Discover without looking ahead

Run the separator using only observed misses. For each winning rival let $F$ contain its late first detections on still unqueried cells. Keep one nonnegative weight $y_F$ per round, with a constraint for every possible prefix

$$
\sum_{F\text{ with }(i,j)\in F,\ j\le t} y_F \le C_i(t).
$$

Here $j$ denotes a time. Increase the new weight until some affected prefix becomes tight. Among ties choose the smallest row index then the earliest end. Buy the prefix and retain all observed values. A tight prefix left over from an earlier round may yield a zero increment. Every step acquires at least one new cell. An empty $F$ while a rival wins proves impossibility.

Let $d$ be the maximum number of rows in any revealed constraint, or zero without a rival. On certifiable instances, every offline certificate buys a prefix covering each constraint, even though the algorithm does not know which cells are negative. Thus summing the inequalities over its purchases gives $\sum_F y_F\le\mathrm{OPT}$. Each final purchased prefix is tight, and one constraint charges at most $d$ final prefixes. Therefore

$$
\text{online price}\le d\sum_F y_F\le d\,\mathrm{OPT}.
$$

The [submodular covering literature](QUERIES.md) already gives the general principle and online factor. The reduction to these constraints, their width and a matching example in this schedule family are the points to check here.

**Tight deterministic example.** For any $d\ge1$, use grid 0,1,2 and unit prices. Let $d$ paths first hit at 1, and $d+1$ first hit at 2. Only endpoints compete with the full schedule. On persistence that rival costs one unit less overall. One disclosed terminal miss suffices since the reference work per detection exceeds one. Hide exactly one miss among the $d$ early rows, all of equal continuation price. In the worst case every correct deterministic method seeking an observed certificate must inspect all $d$ rows before finding the miss. Hindsight pays for one. No smaller uniform factor is possible for this model. This lower bound uses the classical search adversary.

## What changes on the fitting records

Use the two sets of 64 fitting paths in [the released log](../../pace/results/paths.jsonl) with the per-task prices from [the freeze](../../pace/results/freeze.json). Hold prices external to the information problem, since they came from full paths. No evaluation trajectories, new training or timing measurements enter. The implementation processes an in-memory log as a callback. Only retrospective algorithms receive the full miss set. Row order is the stored order, with zero-based indices.

| Dataset | Available post-hit cells | Minimum named cells | Blind batch sizes | Minimum prefix steps in grid intervals | Online prefix intervals | Online rows resumed |
|---|---:|---:|---|---:|---:|---:|
| Letter | 458 | 2 | 5 | 2 | 3 | 3 |
| ISOLET | 86 | 4 | 4, 5 | 4 | 6 | 6 |

The online prefix rule buys fresh one-interval prefixes here, whether setup is free or costs ten updates. These figures depend on tie breaking and order. A simple scan of each offending group until its second failure buys exactly the same cells in the stored order. The competitive method has no cost advantage here.

**An exact setup sensitivity.** Write $c=5a+v$ for one additional interval with its validation. Every prefix certificate must buy at least two intervals for Letter and four for ISOLET by the [minimum-cell lower bounds](README.md). Different offending groups require distinct rows. Letter can use one row, 20 through 45. ISOLET can use two rows, 8 through 70 and 16 through 65. The [solver](replay.py) verifies both. Hence the following prices are exact for **all** $b\ge0$.

| Dataset | Minimum price | Online price at the two tested setups | Continue every post-hit path at zero setup |
|---|---:|---:|---:|
| Letter | $2c+b$ | $3(c+b)$ | 1,305,091,152 |
| ISOLET | $4c+2b$ | $6(c+b)$ | 1,081,253,576 |

These are modeled price units. Here $c$ is 2,849,544 and 12,572,716 respectively. Several minimum witnesses exist. The table charges post-hit work only. Dense monitoring to the first hit already costs 1,631,144,880 and 11,873,184,952 units respectively. Paying for checkpoints on every eligible row could overwhelm any gain, especially on ISOLET.

[Implementation](prefix.py) and [independent exhaustive checks](test_certify.py) use integer costs. The two setup values are sensitivity examples selected after inspecting the records. They are not measurements of serialization. No claim about wall time follows.

## Can incremental acquisition beat that simple scan?

We compared the two methods above with a third that chooses the least expensive extension of any current frontier row. Break ties by row index, then time. This greedy comparator has no claimed competitive factor. It was added after we saw the first tie.

Hold first hits, prices, row slots and other groups fixed. Permute **whole post-hit patterns** among the row slots in each group requiring misses. For Letter these are the five paths that first hit at 35. For ISOLET these are five at 55 and four at 60. Collapsing repeated patterns leaves 60 distinct assignments for Letter and 240 for ISOLET. Average uniformly within each dataset. These are relabelings of the same data. They give no independent statistical replication.

At both tested setup prices the dual rule tied the scan on every assignment. The greedy comparator was more sensitive to order. Each triple below counts cheaper, equal and more expensive outcomes relative to the scan.

| Dataset | Free setup | Setup priced at ten updates | Sum of scan intervals | Sum of greedy intervals | Sum of greedy rows resumed |
|---|---:|---:|---:|---:|---:|
| Letter | 8 / 12 / 40 | 20 / 0 / 40 | 180 | 210 | 150 |
| ISOLET | 66 / 84 / 90 | 240 / 0 / 0 | 1,376 | 1,384 | 904 |

The scan resumes one row per interval. On these assignments the summed greedy counts in the table are constant across all nonnegative setup prices. To check this, fix the previous choices of the deterministic algorithm. Each next purchase costs an integer multiple of $c$ plus either zero or one setup. Hence its ordering can change only at nonnegative integer multiples of $c$, regardless of the previous choices. There are at most 16 intervals. The replay checks each possible breakpoint, one midpoint per open interval and a representative above the last breakpoint. The recorded values of $c$ are both even, so these representatives are exact integers.

The greedy price advantage summed over assignments is therefore $30b-30c$ on Letter and $472b-8c$ on ISOLET. The average greedy cost beats the scan exactly for $b>c$ and $b>c/59$, respectively. This is an order-averaged, retrospective result for these two inputs. For example, at the ten-update price greedy is more expensive than the scan on two thirds of Letter assignments despite its lower mean. At zero setup both average comparisons favor the scan. Any experimental test of the crossover needs measured setup costs and new data.
