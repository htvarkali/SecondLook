# How much could a perfect restart decision save?

**Exploratory diagnostic.** The [initial specification](https://github.com/htvarkali/curvature-research/issues/23#issuecomment-8210095785) was added during evaluation, outside the [frozen protocol](../../PROTOCOL.md). It was motivated by the short training horizon and boundary cutoffs. These are finite-record calculations. They do not change the original thresholds, decisions, comparison family or uncertainty statements.

In **four of eight ordinary settings**, even a free signal that reveals the future at update 10 cannot save 15% over the fitted TimeCheap rule. At the actual four-update fee, **five of eight** have that limitation. Thus the original requirement of six qualifying settings could not have been met on these particular records by any single decision of this kind. In the other three settings the attainable improvement leaves room for a better decision, without showing that an observable feature can deliver it.

## Exact comparison

Use the same complete, uninterrupted first-hit records for all policies. For a hit at or before checkpoint $t=10$, count its actual cost and reward immediately. Let $S$ be the number of these early hits, $Q$ the number still training at the checkpoint and $h$ the fee charged to **every** survivor. Write

$$
B_h=\sum_i \min(T_i,t) + hQ.
$$

A miss by update 80 has $T_i=+\infty$. For finite hits after the checkpoint, sort the delays $d_i=T_i-t$ into increasing order. Consider a privileged rule that knows the future at the checkpoint. It must use the same starts and can only quit at the checkpoint or continue to a hit or deadline. Any continuation that misses adds work without reward. Among all choices retaining exactly $k$ late hits, exchanging a slower one for a faster one weakly reduces total cost. The optimal attainable work per hit on this record is therefore

$$
R_h^*=\min_{0\leq k\leq m,\ S+k>0}
\frac{B_h+\sum_{j=1}^k d_{(j)}}{S+k},
$$

where $m$ is the number of finite late hits. A common deadline of 80 suffices to realize this optimum with knowledge of future hit times. Shorter deadlines cannot improve it. With no possible hits the ratio is undefined.

For a target $r$ the minimum total cost minus $r$ times the hit count is

$$
F_h(r)=B_h-rS-\sum_{j=1}^m\max(0,r-d_j).
$$

Retain each delay below $r$, with ties optional. For positive base cost and at least one hit, $F_h(r)\leq0$ exactly when some choice attains cost **at most** $r$. Hence with $Q>0$ the largest compatible fee is $-F_0(r)/Q$. A negative value rules out the desired reduction even with a free signal. With no survivors a fee cannot affect the outcome.

## Ordinary starts

All costs are in charged updates per hit. The fourth and fifth numeric columns show the minimum possible costs with free and paid information, respectively, after the column for the actual fitted rule. The target is 85% of the observed TimeCheap cost. The fee cap is per survivor. Eligibility here addresses only the size of the saving against TimeCheap.

| Setting | TimeCheap | Target | TimeRich | Free optimum | Paid optimum | Fee cap | Paid target feasible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| digits_conv_adamw | 99.392 | 84.483 | 104.810 | 74.577 | 79.995 | 7.313 | Yes |
| digits_conv_sgd | 76.028 | 64.624 | 79.413 | 67.037 | 72.148 | -1.732 | No |
| digits_resmlp_adamw | 69.268 | 58.878 | 73.433 | 64.062 | 68.702 | -3.722 | No |
| digits_resmlp_sgd | 141.691 | 120.438 | 149.044 | 81.788 | 89.263 | 20.683 | Yes |
| fashion_conv_adamw | 77.170 | 65.595 | 73.884 | 64.005 | 68.803 | 1.268 | No |
| fashion_conv_sgd | 69.749 | 59.287 | 74.700 | 63.920 | 68.677 | -3.512 | No |
| fashion_resmlp_adamw | 153.689 | 130.636 | 160.551 | 77.405 | 85.221 | 27.239 | Yes |
| fashion_resmlp_sgd | 67.638 | 57.493 | 71.996 | 60.332 | 65.491 | -1.948 | No |

There were no early hits in these 2,048 attempts. The charge changes feasibility in the Fashion convolutional AdamW cell. Even free perfect information misses the target in four others. Values are rounded for display only. The figures use the original seed-zero TimeCheap policy as the reference, without optimizing it again.

## Scope and verification

The bound assumes a mandatory charge to every survivor and an identical continuation path through the original deadline. It does not cover earlier or repeated decisions, changed optimization trajectories, a different horizon, or measured device time. The 15% requirement concerns observed work. This argument gives no population limit or statistical significance. It does not validate the target as a meaningful quality guarantee. A later study could calibrate feasibility on development starts before freezing a new research question.

An independent calculation over distinct hit thresholds agreed with the counts. The sorted formula was also checked against exhaustive subset choice in 4,802 synthetic cases across two fees. To reproduce the empirical counts, save the following as opportunity.py and run it with this directory as its argument using Python 3.12. Each output row gives the setting, cohort, reference, target, free optimum, paid optimum and fee cap. Use the test rows for the table. The shifted rows are separate and remain undefined when there are no hits.

~~~python
"""Exploratory finite-sample bound. Usage: python opportunity.py path/to/wave-0"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import accumulate
from pathlib import Path
import csv, sys


def ceiling(hits, r):
    """None for a miss. The checkpoint at 10 precedes all continuation cutoffs."""
    early = sum(x is not None and x <= 10 for x in hits)
    q = len(hits) - early
    base = sum(min(x,10) if x is not None else 10 for x in hits)
    delays = sorted(x-10 for x in hits if x is not None and 10 < x <= 80)
    if not (early or delays):
        return None, None, None
    def optimum(h):
        return min(F(base+h*q+extra,early+k)
                   for k,extra in enumerate(accumulate(delays,initial=0)) if early+k)
    if q and r is not None:
        cap = (early*r + sum(max(0,r-d) for d in delays) - base) / q
        assert (optimum(4) <= r) == (cap >= 4)
    else:
        cap = None
    return optimum(0), optimum(4), cap


def show(path):
    groups = defaultdict(list)
    for row in csv.DictReader((path/'decisions.csv').open()):
        if row['method']=='TimeCheap' and row['forest_seed']=='0':
            groups[row['cell'],row['split']].append(row)
    assert len(groups)==16
    for (cell,split),rows in sorted(groups.items()):
        assert len(rows)==len({x['seed'] for x in rows})==dict(test=256,shift=64)[split]
        n = sum(int(x['success']) for x in rows)
        ref = sum(F(x['cost']) for x in rows)/n if n else None
        goal = F(17,20)*ref if ref else None
        hits = [int(x['hit']) if x['hit'] else None for x in rows]
        free,paid,cap = ceiling(hits,goal)
        values = [ref,goal,free,paid,cap]
        print(cell,split,*['undefined' if x is None else f'{float(x):.3f}' for x in values])


if __name__=='__main__':
    show(Path(sys.argv[1]))
~~~
